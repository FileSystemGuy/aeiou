"""IO500's ior-hard (brief item 88, stage A3): one file every rank shares, written in 47,008-byte
transfers interleaved by rank and read back, as IO500 at 81c4196 runs it with IOR e4e4578 under its
POSIX backend (`IO500_REGISTER.md` F1, F2, F3, F5, F6, F13, F15).

IO500 restricted to ior-hard-write and ior-hard-read: rank 0 makes the data directory's `ior-easy`
and `ior-hard` directories (IO500's setup makes both whatever runs) and checks for an old file;
every rank opens the one file with `O_CREAT` and writes segment s at block s x ranks + rank, one
transfer a block (`-t 47008 -b 47008 -s SEGMENTS`), `lseek` then `write`, `fsync` and `close`,
IOR's barriers between open, transfers, and close (`-g`); reads back the blocks of the rank
`host_ranks` past it (`-C -Q 1`, ranks placed on hosts in blocks); then IO500's cleanup, every
rank's unlink of its ior-easy file (none here) and rank 0's of the shared file and the
directories. The count of segments is a parameter (D1): IO500 takes it from its clock, every rank
writing the largest count any reached. The data is IOR's `timestamp` buffer (contract 0.41's
`content`, F13, F16).

Not here: rank 0's `access(F_OK)` before its create and its `statfs` once a phase (G10), IOR's
verification of every word read (`-R`, F4; the third arm, G5), and the removal of the data
directory itself at IO500's end (the run's root is kept: its manifest is written there).
"""
from aeiou import Workload, clock, gpu_id, word

w = Workload("ior_hard", doc="IO500's ior-hard: one shared file, 47,008-byte transfers interleaved by rank, written, "
                              "fsynced, and read back by another rank, as IO500 runs IOR.")
P = w.P
w.param("segments", kind=int, unit="count",
        doc="segments a rank writes and reads, one transfer each: IO500's count after stonewalling, the same on "
            "every rank (D1)")
w.param("xfer", 47008, unit="bytes", doc="IOR's transfer and block size in ior-hard, fixed by IO500")
w.param("signature", 4711, unit="count",
        doc="IOR's timestamp signature (-G): IO500 hashes the phase's name with the run's start time, so it "
            "changes every run; its words are rank << 32 | signature + i")

SEED = 0x10500b
top = w.namespace("io500_dirs", pattern="{name}", fields={"name": str}, size=0, seed=SEED)
# the directory a field, so the namespace's root is the run's and IO500's setup makes `ior-hard` itself
hard = w.namespace("ior_hard_file", pattern="{dir}/file", fields={"dir": str}, size="as_written", seed=SEED,
                   content=gpu_id * 2**32 + P.signature + word())
easy = w.namespace("ior_easy_file", pattern="{dir}/ior_file_easy.{rank:08}", fields={"dir": str, "rank": int},
                   size=0, seed=SEED)            # ior-easy's files, which IO500's cleanup removes whatever ran


def ior_phase(a, label, h, how, op, who):
    """IOR's test as IO500 runs it (F1): a barrier, open, a barrier, the transfers (and a write's
    fsync, -e), a barrier, close, a barrier, then its stat of the file (CheckFileSize). Rank
    `who`'s block of segment s is s x ranks + who. Its time is the latest close's end less the
    earliest open's start, emitted on rank 0's clock."""
    with a.phase(label):
        a.barrier("global")
        t_open = a.let(f"{op}_t_open", clock())
        a.open(h, how, mode=0o664 if op == "write" else None)
        a.barrier("global")
        with a.loop(f"{op}_s", P.segments) as seg:
            a.lseek(h, (seg * P.replicas + who) * P.xfer, "SET")
            if op == "write":
                a.write(h, P.xfer)
            else:
                a.read(h, P.xfer)
        if op == "write":
            a.fsync(h)
        a.barrier("global")
        a.close(h)
        t_close = a.let(f"{op}_t_close", clock())
        a.barrier("global")
        a.stat(h)
        a.emit(f"{op}_start", t_open, "min")
        a.emit(f"{op}_end", t_close, "max")
        a.emit(f"{op}_bytes", P.segments * P.xfer, "sum")


with w.actor("rank", count=P.replicas) as r:     # an IO500 rank an instance (D5)
    f = r.let("f", hard.object(dir="ior-hard"))
    with r.phase("setup"), r.when(gpu_id == 0):
        for d in ("ior-easy", "ior-hard"):        # IO500's setup: u_create_datadir, each phase's directory
            r.stat(top.object(name="."))
            r.stat(top.object(name=d), expect=["ENOENT"])
            r.mkdir(top.object(name=d), mode=0o700)
    r.barrier("global")
    with r.when(gpu_id == 0):
        r.stat(f, expect=["ENOENT"])              # IOR's check for an old file to remove, rank 0's alone (ior.c 1252)
    ior_phase(r, "ior-hard-write", f, "RDWR|CREAT", "write", gpu_id)
    ior_phase(r, "ior-hard-read", f, "RDONLY", "read", (gpu_id + P.host_ranks) % P.replicas)   # -C -Q 1 (F6)
    with r.phase("cleanup"):                       # IO500's cleanup: each rank its ior-easy file, rank 0 the rest
        r.barrier("global")
        r.unlink(easy.object(dir="ior-easy", rank=gpu_id), expect=["ENOENT"])
        r.barrier("global")
        with r.when(gpu_id == 0):
            r.rmdir(top.object(name="ior-easy"))
            r.rmdir(top.object(name="mdtest-easy"), expect=["ENOENT"])
            r.unlink(f)
            r.rmdir(top.object(name="ior-hard"))
            r.rmdir(top.object(name="mdtest-hard"), expect=["ENOENT"])

if __name__ == "__main__":
    w.write()
