"""ABSTRACTS.md §4a: checkpoint restore into the same topology (DCP load).

Every rank reads the same small .metadata, then its own shard file; with `shard_readers` ranks
sharing a shard (replicated state saved once), those ranks read the same file (fan-in).
The namespaces are inputs: a previous `dcp_save` run wrote them and left its
`.aeiou-namespace.json`; this run may not modify them (schema/README.md V14). Item offsets are a parameter
table: prefix sums of §3's item sizes plus the per-item header and trailer.

The item loop is the trace of `torch.distributed.checkpoint.load` (2026-10-01, torch 2.14,
workloads/checkpointing/dcp-load): one `torch.load` per item on a view of the shard file, through one
Python BufferedReader of `buf` bytes, the items taken in the order of the state dict, its top-level
keys sorted and what each holds as it stands (`read_order`; a flat one's names sorted, as traced), which is not the order they lie in the file. Every `tell` is an `lseek(0, CUR)`,
26 per item. A seek to a target inside the buffer costs nothing; one outside it is an `lseek` and
empties the buffer, and the next read fills it with `buf` bytes from there (short at EOF). So what
an item costs depends on where the buffer was left: `bst` carries its start from item to item
(`bst @ k-1`), and the three tests on it (`head_in`, `end_in`, `far`) decide which seeks and fills
are issued. The storage's part past the buffer is one direct read, which leaves the buffer empty.
"""
from aeiou import ceil_div, gpu_id, MiB, min_, st_blksize, when, Workload

w = Workload("dcp_load",
             doc="DCP load: every rank reads .metadata, then the items of its shard file (fan-in `shard_readers`).")
P = w.P
# the job's and the model's: a case gives them (DESIGN_REVIEW.md §3.78 points 1, 4), the checkpoint a dcp_save case wrote
w.param("items", kind=int, unit="count", doc="read items per rank: the model's parameter table (about 900 for an 8B model under FSDP2)")
w.param("item_bytes", kind=list[int], unit="bytes", doc="storage bytes of the item at each place in the file, on each rank: a case holds at the GPU counts it declares")
w.param("item_off", kind=list[int], unit="bytes",
        doc="the item's offset in the file: prefix sums of hdr + item_bytes + trailer - item_bytes mod 64, as §3 writes them")
w.param("read_order", kind=list[int], unit="count",
        doc="the place in the file of the k-th item read: the items sorted by name (layer.10 before layer.2), "
            "against the writer's state-dict order")
w.param("shard_readers", kind=int, unit="count", doc="ranks that read the same shard file (replicated state saved once); 1 when fully sharded (`replicas` until contract 0.32, which reserves the name)")
w.param("meta_bytes", kind=int, unit="bytes",
        doc=".metadata size, measured per job: the global plan's pickle (traced 2,606 bytes for 6 items on 2 ranks)")
w.param("restore_step", kind=int, unit="count", doc="the checkpoint step read: one the writing run saved")
# the library's (torch 2.14's torch.load of a torch.save framing)
w.param("hdr", 704, unit="bytes", doc="per item, before the storage, as §3 writes it (traced 2026-10-01, torch 2.14)")
w.param("trailer", 873, unit="bytes", doc="per item, after the storage, less the storage's length mod 64 (the next record is aligned), as §3 writes it")
w.param("rec2", 236, unit="bytes", doc="offset in an item of its second zip record, where the reader goes after the central directory (traced)")
w.param("eocd_scan", 4096, unit="bytes", doc="the zip reader looks for the end record in the last 4096 bytes of an item")
w.param("tail_back", [22, 42, 98, 561, 727, 857], unit="bytes",
        doc="the item at the end of the file only: a fill there stops at EOF and is used up by the read that caused it, so each "
            "later step of the zip reader (end record, zip64 locator and record, central directory, the two records after the "
            "storage) is a fill of its own, this many bytes before the end (traced)")
# the storage's, as the application reads it (point 11)
w.param("buf", st_blksize(of="ckpt", fallback=1 * MiB), unit="bytes",
        doc="Python BufferedReader size = st_blksize of the shard file; every buffer fill asks for this much")
w.param("meta_buf", st_blksize(of="ckpt_meta", fallback=1 * MiB), unit="bytes",
        doc="pickle.load's BufferedReader size = st_blksize of the .metadata file")

SEED = 0x5eed_da82   # the same namespace seed §3 wrote with, so the bytes agree
LAST = P.items - 1                                   # the item at the end of the file
FSIZE = P.item_off[LAST] + P.hdr + P.item_bytes[LAST] + P.trailer - P.item_bytes[LAST] % 64
ckpt = w.namespace("ckpt", pattern="ckpt/step_{step:06}/__{rank}_0.distcp", fields={"step": int, "rank": int},
                   size=FSIZE, seed=SEED, input=True)
ckpt_meta = w.namespace("ckpt_meta", pattern="ckpt/step_{step:06}/{name}", fields={"step": int, "name": str},
                        size=P.meta_bytes, seed=SEED, input=True)

with w.actor("gpu", count=P.gpus) as gpu:   # every rank its own shard, as DCP saves (contract 0.32, E7)
    with gpu.phase("restore"):
        with gpu.group("load", measure="load"):                                                      # a rank's restore, to its shard's close: its elapsed time (0.24)
            m = gpu.let("m", ckpt_meta.object(step=P.restore_step, name=".metadata"))
            gpu.open(m, "RDONLY|CLOEXEC")
            gpu.fstat(m)
            gpu.ioctl(m, "TCGETS", expect=["ENOTTY"])
            gpu.lseek(m, 0, "CUR")
            gpu.read(m, P.meta_buf, repeat=ceil_div(P.meta_bytes, P.meta_buf))                    # pickle.load: fills, the last short; no EOF read
            gpu.close(m)
            c = gpu.let("c", ckpt.object(step=P.restore_step, rank=gpu_id // P.shard_readers))   # fan-in
            gpu.open(c, "RDONLY|CLOEXEC")
            gpu.fstat(c)
            gpu.ioctl(c, "TCGETS", expect=["ENOTTY"])
            gpu.lseek(c, 0, "CUR")
            with gpu.loop("k", P.items) as k:                                           # one torch.load per item, in the state dict's order
                t = gpu.let("t", P.read_order[k])
                o = gpu.let("o", P.item_off[t])
                n = gpu.let("n", P.hdr + P.item_bytes[t] + P.trailer - P.item_bytes[t] % 64)   # the item: a zip archive of one storage
                pb = gpu.let("pb", when(k == 0, -1, gpu.ref("bst").at(k - 1)))          # where the buffer starts; -1: it is empty
                head_in = gpu.let("head_in", (pb >= 0) & (pb <= o) & (o < min_(pb + P.buf, FSIZE)))
                be = gpu.let("be", min_(when(head_in, pb, o) + P.buf, FSIZE))           # the buffer's end once the head is in it
                end_in = gpu.let("end_in", o + n < be)                                  # the whole item is in the buffer
                far = gpu.let("far", n > P.buf)                                         # no fill at the item holds its end record
                last = gpu.let("last", o + n == FSIZE)
                # a buffer no longer than the search for the end record (4096: ext4, XFS, tmpfs; traced 2026-12-30): the fill
                # there ends at the item's own end, and each later step back is a fill, as at EOF; `near`, the item ends
                # within that search of the buffer, which goes on from the buffer's end with no seek
                tight = gpu.let("tight", far & (P.buf <= P.eocd_scan))
                near = gpu.let("near", tight & (n - P.eocd_scan < P.buf))
                rest = gpu.let("rest", P.hdr + P.item_bytes[t] - P.buf)                 # of the storage, past the buffer
                gpu.let("bst", when(~end_in & far & (rest > 0), when(tight & (rest <= P.buf), o + P.buf, -1), when(head_in & end_in, pb, o)))
                with gpu.when(~head_in):
                    gpu.lseek(c, o, "SET")
                gpu.lseek(c, 0, "CUR")
                with gpu.when(~head_in):
                    gpu.lseek(c, o, "SET")
                with gpu.loop("tell2a", 2):
                    gpu.lseek(c, 0, "CUR")
                with gpu.when(~head_in):
                    gpu.read(c, P.buf)                                                  # the magic: a fill at the item
                with gpu.loop("tell2b", 2):
                    gpu.lseek(c, 0, "CUR")
                with gpu.when(~end_in):                                                 # the view's length: a seek to its end
                    with gpu.when(o + n > be):
                        gpu.lseek(c, o + n, "SET")                                      # (free when the end is the buffer's own, at EOF)
                    gpu.lseek(c, 0, "CUR")
                    gpu.lseek(c, o, "SET")                                              # the buffer is gone
                    gpu.lseek(c, o, "SET")
                    gpu.lseek(c, 0, "CUR")
                    gpu.read(c, P.buf)                                                  # the magic again
                    with gpu.when(far & ~near):
                        gpu.lseek(c, o + n - P.eocd_scan, "SET")
                    gpu.lseek(c, 0, "CUR")
                    with gpu.when(far):
                        gpu.read(c, P.buf)                                              # end record and central directory, and what follows the item
                    with gpu.when(last | tight), gpu.loop("b", P.tail_back.len) as b:   # at EOF each step back is a fill
                        with gpu.when(last | ~near | (n - P.tail_back[b] < P.buf)):     # (and in `near`, one before the last fill)
                            gpu.lseek(c, o + n - P.tail_back[b], "SET")
                            gpu.read(c, P.buf)
                    with gpu.loop("tell8", 8):
                        gpu.lseek(c, 0, "CUR")
                    with gpu.when(far | last):
                        gpu.lseek(c, o + P.rec2, "SET")
                    gpu.lseek(c, 0, "CUR")
                    with gpu.when(far | last):
                        gpu.read(c, P.buf)                                              # the records before the storage
                    with gpu.loop("tell5", 5):
                        gpu.lseek(c, 0, "CUR")
                    with gpu.when(far | last):
                        gpu.lseek(c, o, "SET")
                    gpu.lseek(c, 0, "CUR")
                    with gpu.when(far | last):
                        gpu.read(c, P.buf)                                              # data.pkl, and the storage's first part
                    with gpu.loop("tell3", 3):
                        gpu.lseek(c, 0, "CUR")
                    with gpu.when(far & (rest > 0)):
                        gpu.read(c, when(tight & (rest <= P.buf), P.buf, rest))         # the rest of the storage: one read past the buffer, or a fill
                with gpu.otherwise(), gpu.loop("tell21", 21):                                # every seek lands in the buffer: only the tells
                    gpu.lseek(c, 0, "CUR")
            gpu.close(c)
        gpu.barrier("global")

if __name__ == "__main__":
    w.write()
