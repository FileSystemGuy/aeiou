"""ABSTRACTS.md §4b: model load for serving (safetensors shards, vLLM/TGI shape).

Every process reads the model's small JSON files, then every shard: an 8-byte header length,
the JSON header, then the byte range of each tensor it needs. The calls around those touches
are the trace of `safetensors.safe_open(framework="pt")` under `from_pretrained` (2026-10-01,
safetensors 0.8, workloads/model-loading/safetensors-load): the library maps each shard twice, once to parse
the header and once as the tensors' storage, advises the kernel that access is sequential, and
closes both descriptors before any tensor byte is touched. It issues no `read`: the reads
below are what the mappings touch, and `--posix mmap` is the application's own API here.
Which bytes of a tensor a process touches is still the draft's [verify] (a serving engine with
GPUs was not traced): the traced loader touches none until the tensor is used. Tensor-parallel rank `gpu mod tp` takes a 1/TP slice: contiguous for
column-parallel weights, one piece per row for row-parallel ones (a page-fault storm under
`--posix mmap`), and the whole tensor for replicated ones (norms, biases). The tensor
table is a set of parallel parameter arrays indexed by t; `tensors_in(s)` of the paper form is
a loop over all tensors guarded by `shard[t] == s`. The model's shards and tensor table and the
deployment's `tp` (the reserved one since contract 0.32, a case's fragments set it) are required (DESIGN_REVIEW.md §3.78, 2026-10-23): a real model's table is a
parameter file built by `aeiou-params safetensors` from its shards (schema/README.md §8), the
shape/parameters split this abstract motivated (DESIGN_REVIEW.md §3.19, §3.27), and the
five-tensor stand-in the defaults held until then is the case five-tensors, not measured.
"""
from functools import reduce

from aeiou import const, gpu_id, KiB, max_, when, Workload

w = Workload("safetensors_load", posix="mmap",     # safetensors maps the shards and never calls read
             doc="Every process reads every safetensors shard, touching its tensor-parallel slice of each tensor (fan-in G).")
P = w.P
w.param("shards", kind=int, unit="count", doc="the model's shard files")
w.param("shard_bytes", kind=int, unit="bytes", doc="every shard is modeled at the largest shard's size")
w.param("hdr_len", kind=list[int], unit="bytes", doc="JSON header per shard")
w.param("configs", 3, unit="count", doc="small JSON files read before the shards: config.json, model.safetensors.index.json, generation_config.json (traced)")
w.param("config_bytes", 4 * KiB, unit="bytes", doc="[config] modeled at one size; traced 832, 5,701 and 203 bytes")
# the tensor table, one column per parameter array; index t (a real model's table comes from
# `aeiou-params safetensors`, workloads/model-loading/safetensors-load/params/synthetic.params.json is one)
w.param("shard", kind=list[int], unit="count", doc="which shard holds tensor t")
w.param("off", kind=list[int], unit="bytes", doc="tensor t's offset in its shard")
w.param("bytes", kind=list[int], unit="bytes", doc="tensor t's length")
w.param("split", kind=list[str],
        doc="column: contiguous 1/tp slice; row: one piece per row; full: replicated, read whole")
w.param("rows", kind=list[int], unit="count", doc="tensor t's rows (1 unless its split is row)")
w.param("row_bytes", kind=list[int], unit="bytes", doc="the bytes of one of tensor t's rows")

model = w.dataset("model", pattern="model/model-{id:05}.safetensors", layout="whole", access="indexed", count=P.shards,
                  size=const(P.shard_bytes), seed=0x5eed_da7c)
config = w.dataset("config", pattern="config/config-{id}.json", layout="whole", access="indexed", count=P.configs, size=const(P.config_bytes),
                   seed=0x5eed_da7d)   # beside the shards in the real layout; a dataset has its root to itself here (V13)

# the table's rows, by its longest column: one column cut short is then refused as an index past its end, where its
# tensors were left out (2026-12-30; until then the rows were `shard`'s, a tensor of a shard past the model's was never
# read, and one of a split misspelled was read whole)
tensors = reduce(max_, [column.len for column in (P.shard, P.off, P.bytes, P.split, P.rows, P.row_bytes)])

with w.actor("gpu", count=P.gpus) as gpu:   # every GPU loads its slice; tp the reserved one (contract 0.32, brief item 85)
    rank = gpu.let("rank", gpu_id % P.tp)

    def share(n):
        """The rank's part of n bytes, from n * rank // tp: n // tp where tp divides n, as `aeiou-params safetensors` holds
        a table to; at another tp the ranks still read all n between them (2026-12-29; until then n mod tp were lost)."""
        return n * (rank + 1) // P.tp - n * rank // P.tp

    with gpu.phase("load"):
        with gpu.loop("i", P.configs) as i:                                   # json.load(open(...)): Python reads size + 1, then EOF
            j = gpu.let("j", config.file(i))
            gpu.stat(j)
            gpu.open(j, "RDONLY|CLOEXEC")
            gpu.fstat(j)
            gpu.ioctl(j, "TCGETS", expect=["ENOTTY"])
            gpu.lseek(j, 0, "CUR")
            gpu.lseek(j, 0, "CUR")
            gpu.fstat(j)
            gpu.read(j, j.size + 1, repeat="until_eof")
            gpu.close(j)
        with gpu.loop("sh", P.shards) as sh:
            f = gpu.let("f", model.file(sh))
            gpu.stat(f)
            gpu.open(f, "RDONLY|CLOEXEC")                                     # the mapping the header is parsed from
            gpu.fstat(f)
            gpu.read(f, 8)
            gpu.read(f, P.hdr_len[sh])
            gpu.close(f)                                                      # (the application closes it after the second open)
            gpu.open(f, "RDONLY")                                             # the mapping the tensors are views of
            gpu.fstat(f)
            gpu.fadvise(f, "SEQUENTIAL", offset=0, len=f.size)                # the application closes f here: its mapping stays, ours needs the handle
            with gpu.loop("t", tensors) as t:
                with gpu.when((model.file(P.shard[t]).size >= 0) & (P.shard[t] == sh)):   # the size, of a shard the model has not, is refused
                    split = P.split[t]
                    known = (split == "column") | (split == "row") | (split == "full")
                    with gpu.when(P.split[when(known, t, -1)] == "column"):   # another word is refused, as an index outside `split`
                        gpu.read(f, share(P.bytes[t]), offset=P.off[t] + P.bytes[t] * rank // P.tp)
                    with gpu.otherwise():
                        with gpu.when(split == "row"):
                            with gpu.loop("r", P.rows[t]) as r:              # strided: one piece per row
                                gpu.read(f, share(P.row_bytes[t]),
                                         offset=P.off[t] + r * P.row_bytes[t] + P.row_bytes[t] * rank // P.tp)
                        with gpu.otherwise():                                 # replicated: every rank reads it whole
                            gpu.read(f, P.bytes[t], offset=P.off[t])
            gpu.close(f)
        gpu.barrier("global")

if __name__ == "__main__":
    w.write()
