"""The `dcp_load` parameters of a real DCP checkpoint, from its `.metadata`: the items of rank 0's
shard in file order (storage bytes, offsets), and the order `dcp.load` reads them in (the state dict's top-level
keys sorted, what each holds as it stands, which `planner_data` records: `model.layers.2` before `model.layers.10`).
`shard_readers` is 1: every rank of the kit's save wrote a shard file of its own.

An item that is no tensor (an epoch, an optimizer's `lr`) has its length in the file alone: it is kept as the
tensor whose item is nearest that length (its reads are then right within a few, its seeks some 23 too many). State several ranks hold alike is saved once, in one rank's file, and read by
every rank from there; the abstract's ranks read their own file only, so what rank 0 reads elsewhere is
left out, and said on stderr (2026-12-30). They are a load of every key the checkpoint has; a job that loads some of
them (the model of a trainer's checkpoint) reads less, and stderr gives the bytes under each (2026-12-31). A rank that saved several files (FileSystemWriter's `thread_count`
above 1) is refused: the abstract's ranks read one."""
import json, math, os, pickle, re, sys

OWN = "__0_0.distcp"
FRAME = 704 + 873            # the abstract's `hdr` and `trailer`: what an item's length in the file has over its storage


def params(m, meta_bytes, step, doc):
    """The parameter file from the checkpoint's unpickled `Metadata` and the `.metadata` file's size."""
    more = sorted({v.relative_path for v in m.storage_data.values() if re.match(r"__0_\d+\.", v.relative_path)} - {OWN})
    if more:
        raise SystemExit(f"params.py: rank 0 saved {', '.join(more)} beside {OWN}, and the abstract's ranks read one file each: "
                         "save the checkpoint with FileSystemWriter's thread_count at 1, its default")
    items = sorted((v.offset, k.fqn, k.offset if k.offset is None else tuple(k.offset), v.length)
                   for k, v in m.storage_data.items() if v.relative_path == OWN)

    def nbytes(fqn, off, length):
        if off is None:
            return max(0, length - FRAME) // 64 * 64
        t = m.state_dict_metadata[fqn]
        c = next(c for c in t.chunks if tuple(c.offsets) == off)
        return math.prod(c.sizes) * t.properties.dtype.itemsize
    paths = getattr(m, "planner_data", None) or {}          # {name: its path in the state dict}, in the state dict's order; none: every name a key
    place = {fqn: i for i, fqn in enumerate(paths)}
    order = sorted(range(len(items)), key=lambda i: (str(paths.get(items[i][1], (items[i][1],))[0]), place.get(items[i][1], -1)))
    return {"params_version": 2, "abstract": "dcp_load", "doc": doc, "params": {k: {"default": v} for k, v in {
        "items": len(items), "item_bytes": [nbytes(f, o, n) for _, f, o, n in items], "item_off": [o for o, _, _, _ in items],
        "read_order": order, "shard_readers": 1, "meta_bytes": meta_bytes, "restore_step": step}.items()}}


def elsewhere(m):
    """What rank 0 reads from other ranks' files, in words, or None: objects, and the part of a tensor at offset zero,
    which is rank 0's on any mesh that counts its ranks in order (`init_device_mesh`; tensor parallel, uneven, HSDP)."""
    own = [v.length for v in m.storage_data.values() if v.relative_path == OWN]
    other = [v.length for k, v in m.storage_data.items() if v.relative_path != OWN
             and (k.offset is None or not any(k.offset))]
    if not other:
        return None
    return (f"{len(other)} of the {len(own) + len(other)} items a rank reads, {100 * sum(other) / (sum(own) + sum(other)):.1f} % of its bytes, are state "
            "every rank holds, or some (HSDP's replicas, a norm under tensor parallelism), saved once in another rank's file, or state of that rank's alone (a later pipeline stage's), which the metadata does not tell apart: every rank's "
            "load reads the first there, and these parameters, whose ranks read their own files alone, leave them out (of the load's reads, at most "
            "about the items' share)")


def keys(m):
    """The bytes under each of the state dict's top-level keys in rank 0's file (under one key alone, those below it), in
    words, for a job that loads some of them; None for a state dict of bare tensors, or where all but one key are under a hundredth."""
    planned = getattr(m, "planner_data", None) or {}
    paths = [(planned.get(k.fqn, (k.fqn,)), v.length) for k, v in m.storage_data.items() if v.relative_path == OWN]
    n = 0
    while paths and all(len(p) > n + 1 and p[n] == paths[0][0][n] for p, _ in paths):
        n += 1
    size = {}
    for p, length in paths:
        size[p[:n + 1]] = size.get(p[:n + 1], 0) + length
    most = sorted(size.items(), key=lambda kv: -kv[1])
    if all(len(p) == n + 1 for p, _ in paths) or 100 * sum(b for _, b in most[1:]) < sum(size.values()):
        return None
    held = ", ".join(f"{'.'.join(map(str, k))} {b:,} bytes" for k, b in most[:5])
    if len(most) > 5:
        held += f", and {len(most) - 5} more of {sum(b for _, b in most[5:]):,} bytes"
    return f"these parameters load all the checkpoint holds ({held} in rank 0's file), as a resume does: a job that loads some of these keys alone reads only theirs"


def main():
    import torch.distributed.checkpoint  # noqa: F401  (the classes the pickle names)
    ckpt, step, doc = sys.argv[1], int(sys.argv[2]), sys.argv[3]
    with open(os.path.join(ckpt, ".metadata"), "rb") as f:
        m = pickle.load(f)
    p = params(m, os.path.getsize(os.path.join(ckpt, ".metadata")), step, doc)
    if said := elsewhere(m):
        print(f"params.py: {said}", file=sys.stderr)
    if said := keys(m):
        print(f"params.py: {said}", file=sys.stderr)
    print(json.dumps(p))


if __name__ == "__main__":
    main()
