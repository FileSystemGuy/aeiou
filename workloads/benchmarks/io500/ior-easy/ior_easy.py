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

A second abstract, `ior_easy_rnd4k`: ior-easy-write, then IO500's ior-rnd4K-easy-read in place of
ior-easy-read (G11): each rank `stat`s the file of the rank `2 × host_ranks` past it (`-C -Q 2`)
for its size, then reads `reads` blocks of 4 KiB from it, `lseek` then `read`, block k the k-th
value of IOR's LFSR permutation of the file's blocks seeded by that rank + 1 (`-z -z -z`, contract
0.42's `permute`); `reads` a parameter, IO500's stonewalled count, every rank going on to the
largest (wear-out).

Each rank's `access(F_OK)` of its file before the create, IOR's check for an old file to remove
(contract 0.42, G10). Not here: rank 0's `statfs` once a phase (G10), IOR's verification of every word read (`-R`, F4: the
runner never interprets data; the third arm, G5), and the removal of the data directory itself at
IO500's end (the run's root is kept: its manifest is written there).
"""
from aeiou import MiB, Workload, gpu_id, permute
from io500 import cleanup, ior_easy_files, ior_phase, setup, timestamp_words, top_dirs

SEED = 0x10500e
BLOCK = 4096                                      # ior-rnd4K's -t and -b, fixed by IO500


def ior_easy(rnd4k=False):
    name = "ior_easy_rnd4k" if rnd4k else "ior_easy"
    doc = ("IO500's ior-easy-write and ior-rnd4K-easy-read: a file per rank in 2 MiB transfers, fsynced, then "
           "4 KiB reads of another rank's file in IOR's LFSR order." if rnd4k else
           "IO500's ior-easy: a file per rank, 2 MiB transfers written, fsynced, and read back by "
           "another rank, as IO500 runs IOR.")
    w = Workload(name, doc=doc)
    P = w.P
    w.param("transfers", kind=int, unit="count",
            doc="transfers a rank writes and reads: IO500's count after stonewalling, the same on every rank (D1)")
    w.param("xfer", 2 * MiB, unit="bytes", doc="IOR's transfer size, IO500's ior-easy transferSize (default 2m)")
    w.param("signature", 4711, unit="count",
            doc="IOR's timestamp signature (-G): IO500 hashes the phase's name with the run's start time, so it "
                "changes every run; its words are rank << 32 | signature + i")
    if rnd4k:
        w.param("reads", kind=int, unit="count",
                doc="4 KiB reads a rank makes in ior-rnd4K-easy-read: IO500's count after stonewalling, the same "
                    "on every rank (wear-out, D1)")

    top = top_dirs(w, SEED)
    easy = ior_easy_files(w, SEED, timestamp_words(P.signature))

    with w.actor("rank", count=P.replicas) as r:     # an IO500 rank an instance (D5)
        mine = r.let("mine", easy.object(dir="ior-easy", rank=gpu_id))
        setup(r, top)
        r.stat(mine, expect=["ENOENT"])               # IOR's check for an old file to remove (ior.c 1252)
        r.access(mine, expect=["ENOENT"])             # and its access(F_OK) after it (G10)
        ior_phase(r, "ior-easy-write", mine, "RDWR|CREAT", "write", count=P.transfers, xfer=P.xfer,
                  at=lambda j: j * P.xfer, index="j")
        if rnd4k:
            # -C -Q 2: the file of the rank two hosts on; IOR's pretend rank, which seeds the LFSR
            pretend = r.let("pretend", (gpu_id + 2 * P.host_ranks) % P.replicas)
            theirs = r.let("theirs", easy.object(dir="ior-easy", rank=pretend))
            blocks = r.let("blocks", P.transfers * P.xfer // BLOCK)
            r.stat(theirs)                            # the file's size, the LFSR's range (-s -1)
            ior_phase(r, "ior-rnd4K-easy-read", theirs, "RDONLY", "read", count=P.reads, xfer=BLOCK,
                      at=lambda k: BLOCK * permute("ior_lfsr", n=blocks, seed=pretend + 1, at=k), index="k",
                      tag="rnd4k_")
        else:
            theirs = r.let("theirs", easy.object(dir="ior-easy", rank=(gpu_id + P.host_ranks) % P.replicas))   # -C -Q 1 (F6)
            ior_phase(r, "ior-easy-read", theirs, "RDONLY", "read", count=P.transfers, xfer=P.xfer,
                      at=lambda j: j * P.xfer, index="j")
        cleanup(r, top, easy_mine=mine)
    return w


ior_easy()
ior_easy(rnd4k=True)

if __name__ == "__main__":
    for wl in Workload._registry:
        wl.write()
