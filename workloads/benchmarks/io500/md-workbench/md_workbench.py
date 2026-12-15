"""IO500's md-workbench (brief item 88, stage A5): small files in ten sets a rank, created, then a
FIFO of reads, removals, and creates across the neighbouring ranks' sets, then removed, as IO500 at
81c4196 runs IOR e4e4578's md-workbench under its POSIX backend in its extended mode
(`IO500_REGISTER.md` F20, F21).

IO500 restricted to mdworkbench-create, mdworkbench-bench, and mdworkbench-delete (`-D=10 -O=1
-t=0.0`, `-S` unset, so 3,901 bytes): rank 0 makes the data directory's `ior-easy` and `ior-hard`
directories (IO500's setup) and `mdworkbench`; each rank makes its ten sets `RANK_D` and creates
`precreate` objects a set, item-major; two rounds, each a barrier then `per_round` items of the ten
sets, of rank r − (d+1)'s set d an object stated, read, and removed and of rank r + (d+1)'s one
created; then each rank removes what is left of its sets, and rank 0 the prefix; then IO500's
cleanup. The counts are parameters (D1, G15): IO500 sets both from mdtest-easy-write's rate unless
its configuration gives them.

Not here: rank 0's `statfs` (G10; md-workbench asks no `access` of the data directory); md-workbench's position file
`RESULTS/mdworkbench.status`, IO500's result files (outside the data directory); the round's read
verified (`-X`, G5). Every object carries the timestamp words of the rank its name holds, as
md-workbench makes its buffer with `writeRank` (`md-workbench.c` 702), a round's objects those of
another rank than the writer's: contract 0.42's `field` (G13; until it, the writer's words).
"""
from aeiou import Workload, field, word
from io500 import (cleanup, ior_easy_files, mdworkbench_bench, mdworkbench_create, mdworkbench_delete,
                   mdworkbench_namespaces, setup, top_dirs)

w = Workload("md_workbench", doc="IO500's md-workbench: 3,901-byte objects in ten sets a rank, precreated, then two "
                                  "rounds of stat, read, remove, and create across the neighbouring ranks' sets, then "
                                  "removed, as IO500 runs md-workbench in its extended mode.")
P = w.P
w.param("precreate", kind=int, unit="count",
        doc="objects a set precreated (-P): IO500's precreatePerSet, from mdtest-easy-write's rate unless set (G15)")
w.param("per_round", kind=int, unit="count",
        doc="items a set a round (-I): IO500's filesPerProc, equal to precreate unless set (G15)")
w.param("obj_bytes", 3901, unit="bytes", doc="md-workbench's -S: every object's size, its default under IO500")
w.param("signature", 4711, unit="count",
        doc="md-workbench's timestamp signature (-G): IO500 hashes the phase's name with the run's start time, "
            "so it changes every run; its words are rank << 32 | signature + i")

SEED = 0x105007
top = top_dirs(w, SEED)
# the timestamp words of the rank the object's name holds (G13, F20)
sets, objs = mdworkbench_namespaces(w, SEED, P.obj_bytes, field("rank") * 2**32 + P.signature + word())
easy = ior_easy_files(w, SEED)               # ior-easy's files, which IO500's cleanup removes whatever ran

with w.actor("rank", count=P.replicas) as r:     # an IO500 rank an instance (D5)
    setup(r, top)
    mdworkbench_create(r, top, sets, objs, precreate=P.precreate, size=P.obj_bytes)
    mdworkbench_bench(r, objs, precreate=P.precreate, per_round=P.per_round, size=P.obj_bytes, ranks=P.replicas)
    mdworkbench_delete(r, top, sets, objs, precreate=P.precreate, per_round=P.per_round)
    cleanup(r, top, easy=easy)

if __name__ == "__main__":
    w.write()
