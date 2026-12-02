# Trace of the real writer behind `dcp_save` (2026-10-01)

`ABSTRACTS.md` §11, row 3: `torch.distributed.checkpoint.save` on two ranks (gloo, CPU), a
state dict of six `DTensor`s sharded over the ranks (the FSDP2 shape: one write item per
parameter, half of it on each rank), two checkpoints, written through the loopback NFS mount
of `runner/REFERENCE.md` §7. `kit/save.py --torch-save` writes the same tensors with `torch.save`
on one rank, the variant of `ABSTRACTS.md` §3. What was read off the traces is in
`ABSTRACTS.md` §3 and `DESIGN_REVIEW.md` §3.45.

Versions: Python 3.12.3, torch 2.14.1+cpu, Linux 6.18.

```
C=cases/toy-6-items                                   # from this directory
mkdir /mnt/nfs/out
strace -f --seccomp-bpf -ttt -T -yy -v -e 'verbose=!execve,execveat' -s 0 -e trace=%file,%desc,%network,%process,io_setup,io_submit,io_getevents,io_pgetevents,io_destroy -o trace.txt \
    python kit/save.py /mnt/nfs/out 2 2               # ranks, checkpoints
aeiou-trace metrics trace.txt --root /mnt/nfs/out \
    --instance-root <pid of rank 0> --instance-root <pid of rank 1> -o $C/captures/2026-10-01/trace.metrics.json
aeiou dry-run dcp_save.ast.json --replicas 2 \
    --params-file $C/params.json --metrics-json abstract.metrics.json
aeiou-trace compare $C/captures/2026-10-01/trace.metrics.json abstract.metrics.json
```

Each rank is one instance (`--instance-root`): the abstract's reuse distance is per GPU, and
without it the other rank's writes fall between a rank's own. The rank pids are the two
children of the launcher; they are the processes that open `__0_0.distcp` and `__1_0.distcp`.

`builder/tests/test_trace.py` repeats the last two steps against the committed metrics.
