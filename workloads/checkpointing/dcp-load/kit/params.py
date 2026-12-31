"""The `dcp_load` parameters of a real DCP checkpoint, from its `.metadata`: the items of rank 0's
shard in file order (storage bytes, offsets), and the order `dcp.load` reads them in (sorted names).
`shard_readers` is 1: every rank of the kit's save wrote a shard file of its own.

An item that is no tensor (an epoch, an optimizer's `lr`) has its length in the file alone: it is kept as the
tensor whose item is nearest that length (its reads are then right within a few, its seeks some 23 too many). (2026-12-30)"""
import json, math, os, pickle, sys

OWN = "__0_0.distcp"
FRAME = 704 + 873            # the abstract's `hdr` and `trailer`: what an item's length in the file has over its storage


def params(m, meta_bytes, step, doc):
    """The parameter file from the checkpoint's unpickled `Metadata` and the `.metadata` file's size."""
    items = sorted((v.offset, k.fqn, k.offset if k.offset is None else tuple(k.offset), v.length)
                   for k, v in m.storage_data.items() if v.relative_path == OWN)

    def nbytes(fqn, off, length):
        if off is None:
            return max(0, length - FRAME) // 64 * 64
        t = m.state_dict_metadata[fqn]
        c = next(c for c in t.chunks if tuple(c.offsets) == off)
        return math.prod(c.sizes) * t.properties.dtype.itemsize
    by_name = sorted(range(len(items)), key=lambda i: items[i][1])
    return {"params_version": 2, "abstract": "dcp_load", "doc": doc, "params": {k: {"default": v} for k, v in {
        "items": len(items), "item_bytes": [nbytes(f, o, n) for _, f, o, n in items], "item_off": [o for o, _, _, _ in items],
        "read_order": by_name, "shard_readers": 1, "meta_bytes": meta_bytes, "restore_step": step}.items()}}


def main():
    import torch.distributed.checkpoint  # noqa: F401  (the classes the pickle names)
    ckpt, step, doc = sys.argv[1], int(sys.argv[2]), sys.argv[3]
    with open(os.path.join(ckpt, ".metadata"), "rb") as f:
        m = pickle.load(f)
    print(json.dumps(params(m, os.path.getsize(os.path.join(ckpt, ".metadata")), step, doc)))


if __name__ == "__main__":
    main()
