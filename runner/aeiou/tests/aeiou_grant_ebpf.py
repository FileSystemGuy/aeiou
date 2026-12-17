#!/usr/bin/python3 -I
"""aeiou-grant-ebpf PATH: `cap_bpf,cap_perfmon+ep` on one copy of aeiou-trace that the eBPF tests
(runner/aeiou/tests/capture_ebpf.rs, `privileged`) staged, and on nothing else.

For a developer's own machine, so that the eBPF tests and captures need no password. Installed
root-owned, and allowed by one sudoers line, both in the developer's own terminal:

    sudo install -o root -g root -m 755 runner/aeiou/tests/aeiou_grant_ebpf.py /usr/local/sbin/aeiou-grant-ebpf
    echo "$USER ALL=(root) NOPASSWD: /usr/local/sbin/aeiou-grant-ebpf" | sudo tee /etc/sudoers.d/aeiou-grant-ebpf
    sudo chmod 440 /etc/sudoers.d/aeiou-grant-ebpf && sudo visudo -c

What it allows: any program running as that user may give these two capabilities to a binary it
wrote. What it refuses: any other capability, any file the user does not own (a system binary
included), and any path but `/tmp/aeiou-capture-ebpf-bin-<16 hex>/aeiou-trace.<pid>` in a
directory the user owns and no one else can write. The file is opened without following links
and its capability attribute written through that open file, so it cannot be swapped between the check and the grant.
The installed copy is what runs: after a change here, install it again. CI grants with
`sudo -n setcap` instead (its sudo has no password).
"""
import os
import re
import stat
import struct
import sys

PATTERN = re.compile(r"/tmp/aeiou-capture-ebpf-bin-[0-9a-f]{16}/aeiou-trace\.[0-9]+")
# what `setcap cap_bpf,cap_perfmon+ep` writes (linux/capability.h): VFS_CAP_REVISION_2 with the
# effective flag, then permitted and inheritable, low word then high; CAP_PERFMON 38 and CAP_BPF
# 39 are bits 6 and 7 of the high word. (`setcap` itself refuses a /proc/self/fd path.)
CAPABILITY = struct.pack("<5I", 0x02000000 | 0x1, 0, 0, (1 << (38 - 32)) | (1 << (39 - 32)), 0)


def refuse(why):
    print(f"aeiou-grant-ebpf: {why}", file=sys.stderr)
    sys.exit(2)


def main():
    if len(sys.argv) != 2:
        refuse("usage: aeiou-grant-ebpf /tmp/aeiou-capture-ebpf-bin-<16 hex>/aeiou-trace.<pid>")
    path = sys.argv[1]
    if not PATTERN.fullmatch(path):
        refuse(f"{path}: not a copy of aeiou-trace staged by the eBPF tests")
    uid = os.environ.get("SUDO_UID", "")
    if os.geteuid() != 0 or not uid.isdigit() or int(uid) == 0:
        refuse("run it under sudo, as the user whose copy it is")
    uid = int(uid)
    folder, name = os.path.split(path)
    try:
        dfd = os.open(folder, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW)
        d = os.fstat(dfd)
        if d.st_uid != uid or d.st_mode & 0o022:
            refuse(f"{folder}: not the user's own, or others can write it")
        fd = os.open(name, os.O_RDONLY | os.O_NOFOLLOW, dir_fd=dfd)
    except OSError as e:
        refuse(f"{path}: {e.strerror} (a link, or not there)")
    f = os.fstat(fd)
    if not stat.S_ISREG(f.st_mode) or f.st_uid != uid or f.st_nlink != 1 or f.st_mode & 0o6022:
        refuse(f"{path}: not a regular file of the user's alone (one link, no set-id bit, no one else may write it)")
    os.setxattr(fd, "security.capability", CAPABILITY)
    sys.exit(0)


if __name__ == "__main__":
    main()
