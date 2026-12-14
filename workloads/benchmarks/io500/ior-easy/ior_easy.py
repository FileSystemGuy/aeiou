"""IO500's ior-easy (brief item 88, stage A3): IOR's file per process, written in large transfers and
read back, as IO500 at 81c4196 runs it with IOR e4e4578 under its POSIX backend (`IO500_REGISTER.md`
F1, F2, F3, F5, F6, F13, F15).

IO500 restricted to ior-easy-write and ior-easy-read: rank 0 makes the data directory's `ior-easy`
and `ior-hard` directories (IO500's setup makes both whatever runs); every rank writes its own file,
`lseek` then `write` a transfer, `fsync` and `close`, IOR's barriers between open, transfers, and
close (`-g`); reads back the file of the rank `host_ranks` past it (`-C -Q 1`, ranks placed on
hosts in blocks); removes its file; rank 0 removes the directories. The count of transfers is a
parameter (D1): IO500 takes it from its clock, every rank writing the largest count any reached
(stonewalling's wear-out), and a run whose write phase took less than the stonewall is invalid by
IO500's rules, which a use case's constraint holds after the run. The data is IOR's `timestamp`
buffer, the same bytes at every transfer of a rank (contract 0.41's `content`, F13, F16).

Not here: IOR's `access(F_OK)` before its create and rank 0's `statfs` once a phase (G10), the
random reads of ior-rnd4K-easy-read (G11), IOR's verification of every word read (`-R`, F4: the
runner never interprets data; the third arm, G5), and the removal of the data directory itself at
IO500's end (the run's root is kept: its manifest is written there).
"""
from aeiou import MiB, Workload, clock, gpu_id, word

w = Workload("ior_easy", doc="IO500's ior-easy: a file per rank, 2 MiB transfers written, fsynced, and read back by "
                              "another rank, as IO500 runs IOR.")
P = w.P
w.param("transfers", kind=int, unit="count",
        doc="transfers a rank writes and reads: IO500's count after stonewalling, the same on every rank (D1)")
w.param("xfer", 2 * MiB, unit="bytes", doc="IOR's transfer size, IO500's ior-easy transferSize (default 2m)")
w.param("signature", 4711, unit="count",
        doc="IOR's timestamp signature (-G): IO500 hashes the phase's name with the run's start time, so it "
            "changes every run; its words are rank << 32 | signature + i")

SEED = 0x10500e
top = w.namespace("io500_dirs", pattern="{name}", fields={"name": str}, size=0, seed=SEED)
# the directory a field, so the namespace's root is the run's and IO500's setup makes `ior-easy` itself
easy = w.namespace("ior_easy_file", pattern="{dir}/ior_file_easy.{rank:08}", fields={"dir": str, "rank": int},
                   size="as_written", seed=SEED,
                   content=gpu_id * 2**32 + P.signature + word())


def ior_phase(a, label, h, how, op):
    """IOR's test as IO500 runs it (F1): a barrier, open, a barrier, the transfers (and a write's
    fsync, -e), a barrier, close, a barrier, then its stat of the file (CheckFileSize). Its time
    is the latest close's end less the earliest open's start, emitted on rank 0's clock."""
    with a.phase(label):
        a.barrier("global")
        t_open = a.let(f"{op}_t_open", clock())
        a.open(h, how, mode=0o664 if op == "write" else None)
        a.barrier("global")
        with a.loop(f"{op}_j", P.transfers) as jj:
            a.lseek(h, jj * P.xfer, "SET")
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
        a.emit(f"{op}_bytes", P.transfers * P.xfer, "sum")


with w.actor("rank", count=P.replicas) as r:     # an IO500 rank an instance (D5)
    mine = r.let("mine", easy.object(dir="ior-easy", rank=gpu_id))
    with r.phase("setup"), r.when(gpu_id == 0):
        for d in ("ior-easy", "ior-hard"):        # IO500's setup: u_create_datadir, each phase's directory
            r.stat(top.object(name="."))
            r.stat(top.object(name=d), expect=["ENOENT"])
            r.mkdir(top.object(name=d), mode=0o700)
    r.barrier("global")
    r.stat(mine, expect=["ENOENT"])               # IOR's check for an old file to remove (ior.c 1252)
    ior_phase(r, "ior-easy-write", mine, "RDWR|CREAT", "write")
    theirs = r.let("theirs", easy.object(dir="ior-easy", rank=(gpu_id + P.host_ranks) % P.replicas))   # -C -Q 1 (F6)
    ior_phase(r, "ior-easy-read", theirs, "RDONLY", "read")
    with r.phase("cleanup"):                       # IO500's cleanup: each rank its own file, rank 0 the directories
        r.barrier("global")
        r.unlink(mine)
        r.barrier("global")
        with r.when(gpu_id == 0):
            r.rmdir(top.object(name="ior-easy"))
            r.rmdir(top.object(name="mdtest-easy"), expect=["ENOENT"])
            r.unlink(top.object(name="ior-hard/file"), expect=["ENOENT"])
            r.rmdir(top.object(name="ior-hard"))
            r.rmdir(top.object(name="mdtest-hard"), expect=["ENOENT"])

if __name__ == "__main__":
    w.write()
