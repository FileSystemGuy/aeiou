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

Rank 0's `access(F_OK)` of the file before its create (contract 0.42, G10). Not here: rank 0's
`statfs` once a phase (G10), IOR's
verification of every word read (`-R`, F4; the third arm, G5), and the removal of the data
directory itself at IO500's end (the run's root is kept: its manifest is written there).
"""
from aeiou import Workload, gpu_id
from io500 import cleanup, ior_easy_files, ior_hard_file, ior_phase, setup, timestamp_words, top_dirs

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
top = top_dirs(w, SEED)
hard = ior_hard_file(w, SEED, timestamp_words(P.signature))
easy = ior_easy_files(w, SEED)               # ior-easy's files, which IO500's cleanup removes whatever ran


def blocks(who):
    """Rank `who`'s block of segment s: s x ranks + who."""
    return lambda s: (s * P.replicas + who) * P.xfer


with w.actor("rank", count=P.replicas) as r:     # an IO500 rank an instance (D5)
    f = r.let("f", hard.object(dir="ior-hard"))
    setup(r, top)
    with r.when(gpu_id == 0):
        r.stat(f, expect=["ENOENT"])              # IOR's check for an old file to remove, rank 0's alone (ior.c 1252)
        r.access(f, expect=["ENOENT"])            # and its access(F_OK) after it (G10)
    ior_phase(r, "ior-hard-write", f, "RDWR|CREAT", "write", count=P.segments, xfer=P.xfer, at=blocks(gpu_id),
              index="s")
    ior_phase(r, "ior-hard-read", f, "RDONLY", "read", count=P.segments, xfer=P.xfer,
              at=blocks((gpu_id + P.host_ranks) % P.replicas), index="s")   # -C -Q 1 (F6)
    cleanup(r, top, easy=easy, hard=f)

if __name__ == "__main__":
    w.write()
