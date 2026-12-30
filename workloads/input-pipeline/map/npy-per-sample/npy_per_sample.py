"""ABSTRACTS.md §2: large-sample training (one large .npz file per sample, unet3d shape).

`np.load(path)["x"]` as upstream DLIO's reader (argonne-lcf) issues it (traced 2026-10-01, `workloads/input-pipeline/map/npy-per-sample`):
a buffer fill at offset 0 for the magic, the zip tail (EOCD, the zip64 locator probe, the central
directory), then the archive front to back in buffer fills, with one `tell` per NumPy chunk. The
`x` member is the whole archive but for a few hundred bytes of `y` and directory at the end.
Under a buffer smaller than NumPy's chunk (`st_blksize` 4096, a local file system; traced
2026-10-30, `DESIGN_REVIEW.md` §3.89), each chunk is a read of whole blocks past the buffer and a
refill of it, and the header takes a second fill under zipfile's 4096-byte minimum read.
"""
from aeiou import ceil_div, KiB, MiB, min_, normal, st_blksize, when, Workload

w = Workload("npy_per_sample",
             doc="np.load of one ~140 MiB .npz per sample through a PyTorch DataLoader; magic, zip tail, then the archive front to back.")
P = w.P
# the job and the model on a GPU are a use case's (DESIGN_REVIEW.md §3.78 point 1): required here, the
# Unet3D job (jobs/unet3d.params.json) on each accelerator in cases/unet3d-<accelerator> (§3.81)
w.param("batch", kind=int, unit="count", doc="samples per step: the model's on its accelerator, whose memory sets it")
w.param("workers", kind=int, unit="count", doc="DataLoader worker processes per GPU: the job's")
w.param("prefetch", kind=int, unit="count", doc="batches each worker keeps ahead (prefetch_factor): the job's")
w.param("steps", kind=int, unit="count", doc="steps of the run: the job's")
w.param("sync_every", 1, unit="count", doc="synchronous data parallel (DDP, FSDP): every step waits for the slowest GPU (DESIGN_REVIEW.md §3.71 point 4; 500, the brief's reference workload, until 2026-10-14)")
w.param("step_time", kind=int, unit="ns", doc="compute per step: the model's on its accelerator")
w.param("hdr_read", st_blksize(of="train", fallback=1 * MiB), unit="bytes", doc="Python BufferedReader request = st_blksize; 1 MiB on NFS with rsize 1 MiB (traced 2026-10-01)")
w.param("xfer", st_blksize(of="train", fallback=1 * MiB), unit="bytes", doc="buffer fill under the member read: the same BufferedReader, so st_blksize (traced 2026-10-01)")
w.param("np_chunk", 256 * KiB, unit="bytes", doc="NumPy's read chunk from a zip member (numpy.lib.format BUFFER_SIZE); one tell per chunk")
w.param("cd_len", 102, unit="bytes", doc="central directory bytes: two entries, \"x.npy\" and \"y.npy\" (traced 2026-10-01)")
w.param("framing", 498, unit="bytes", doc="archive bytes that are not x's data: x's local header and npy header (183), the y member (191), central directory (102), EOCD (22); np.savez(x=, y=[0]) (traced 2026-10-01)")
w.param("walk", True, doc="the startup listing: the training script's glob over the corpus, one scandir per directory (traced 2026-10-02); on by default (`enumerate` until 2026-10-13)")
w.param("inventory", False, doc="the startup read of the corpus's inventory, every process, in place of the glob at scale (DESIGN_REVIEW.md §3.73)")
w.param("inv_entry", 27, unit="bytes", doc="[measure] inventory bytes per file: the name below the root (`00000/sample_000000000.npz`) and a newline")
w.param("inv_read", st_blksize(of="train", fallback=1 * MiB), unit="bytes", doc="[measure] the inventory reader's request; Python's BufferedReader asks st_blksize")
w.param("samples", kind=int, scale=True, unit="count", doc="corpus size: the submission's, sized to the dataset rule (PROJECT_BRIEF.md §5)")
w.param("files_per_directory", 10_000, unit="count", doc="[config] files a directory holds, {id div files_per_directory} (contract 0.10); 10,000 as kit/mkcorpus.py writes them")
w.param("sample_mean", kind=int, unit="bytes", doc="mean sample file size: the job's")
w.param("sample_sd", kind=int, unit="bytes", doc="standard deviation of the sample file size: the job's")
EOCD = 22      # end-of-central-directory record
LOCATOR = 20   # zip64 end-of-central-directory locator, probed just before the EOCD

train = w.dataset("train", pattern="train/{id div files_per_directory:05}/sample_{id:09}.npz", layout="whole", access="map",
                  count=P.samples, size=normal(P.sample_mean, P.sample_sd, min=1 * MiB),
                  seed=0x5eed_da7b,
                  inventory={"name": "inventory.txt", "entry": P.inv_entry})


def chunks(npz):
    """NumPy chunks in the `x` member: its data is the archive less the framing."""
    return ceil_div(npz.size - P.framing, P.np_chunk)


with w.actor("gpu") as gpu:
    with gpu.when(P.walk), gpu.phase("walk"):               # glob("…/*/*.npz"): no stat, unlike ImageFolder's walk
        with gpu.loop("d", train.dirs) as d:
            dh = gpu.let("dh", train.dir(d))
            gpu.open(dh, "RDONLY|CLOEXEC|DIRECTORY")                     # the real call adds O_NONBLOCK, which a directory ignores
            gpu.fstat(dh)                                                # os.scandir
            gpu.readdir(dh)
            gpu.close(dh)

    with gpu.when(P.inventory), gpu.phase("inventory"):                # [measure] a Python open and read to EOF
        inv = gpu.let("inv", train.inventory())
        gpu.open(inv, "RDONLY|CLOEXEC")
        gpu.fstat(inv)
        gpu.ioctl(inv, "TCGETS", expect=["ENOTTY"])
        gpu.lseek(inv, 0, "CUR")
        gpu.read(inv, P.inv_read, repeat="until_eof")
        gpu.close(inv)

    with gpu.loader("batches", workers=P.workers, prefetch=P.prefetch, batches=P.steps) as worker:
        with worker.loop("j", P.batch):
            f = worker.let("f", train.consume())
            worker.open(f, "RDONLY|CLOEXEC")
            worker.fstat(f)
            worker.ioctl(f, "TCGETS", expect=["ENOTTY"])
            worker.lseek(f, 0, "CUR")
            worker.read(f, P.hdr_read)                                   # np.load: the magic, one buffer fill at 0
            worker.lseek(f, 0, "END")                                    # zipfile._EndRecData
            worker.lseek(f, 0, "CUR")
            worker.lseek(f, -EOCD, "END")
            worker.read(f, P.hdr_read)                                   # EOCD record: 22 bytes, short
            worker.lseek(f, f.size - EOCD - LOCATOR, "SET")
            worker.read(f, P.hdr_read)                                   # zip64 locator probe: 42 bytes, short
            worker.lseek(f, f.size - EOCD - P.cd_len, "SET")
            worker.read(f, P.hdr_read)                                   # central directory to EOF, short
            worker.lseek(f, 0, "SET")                                    # local header of "x", then its data
            with worker.when((P.xfer >= P.np_chunk) | (P.np_chunk % P.xfer != 0)):
                fills = worker.let("fills", min_(chunks(f) * P.np_chunk // P.xfer, ceil_div(f.size, P.xfer)))   # buffer fills that NumPy drains whole
                with worker.loop("k", fills) as k:                       # (counted in bytes since 2026-12-30: a buffer no multiple of a chunk was read past EOF)
                    worker.read(f, P.xfer)
                    with worker.loop("tf", (k + 1) * P.xfer // P.np_chunk - k * P.xfer // P.np_chunk):
                        worker.lseek(f, 0, "CUR")                        # one tell per NumPy chunk
                worker.read(f, P.xfer, repeat=ceil_div(f.size, P.xfer) - fills)   # the rest, to EOF; the last is short
                with worker.loop("tr", chunks(f) - fills * P.xfer // P.np_chunk + 4):   # its chunks, and four tells of the header parse
                    worker.lseek(f, 0, "CUR")
            with worker.otherwise():                                     # a buffer smaller than a chunk (st_blksize 4096, traced 2026-10-30)
                worker.read(f, P.xfer)                                   # the local header and the npy header
                with worker.loop("th", 3):
                    worker.lseek(f, 0, "CUR")
                worker.read(f, P.xfer)                                   # under zipfile's 4096-byte minimum read
                worker.lseek(f, 0, "CUR")
                with worker.loop("p", ceil_div(f.size - P.xfer, P.np_chunk)) as p:   # a chunk: the BufferedReader reads
                    pos = worker.let("pos", when(p == 0, 2 * P.xfer, p * P.np_chunk + P.xfer))   # whole blocks past its buffer
                    direct = worker.let("direct", min_(P.np_chunk - P.xfer - when(p == 0, P.xfer, 0),   # into NumPy's, then refills it;
                                                       (f.size - pos - 1) // P.xfer * P.xfer))          # the last stops short of the zip tail
                    with worker.when(direct > 0):
                        worker.read(f, direct)
                    worker.read(f, P.xfer)                               # the last is short
                    worker.lseek(f, 0, "CUR")                            # one tell per NumPy chunk
                with worker.loop("tb", chunks(f) - ceil_div(f.size - P.xfer, P.np_chunk)):   # chunks the buffer held
                    worker.lseek(f, 0, "CUR")
            worker.close(f)

    with gpu.phase("train"), gpu.loop("step", P.steps) as step:
        gpu.take("batches")
        gpu.compute(P.step_time)
        with gpu.every(P.sync_every):
            gpu.barrier("global")

if __name__ == "__main__":
    w.write()
