# `aeiou`: the Python builder

Layer 1 of `GRAMMAR_OPTIONS.md` Option D (chosen 2026-09-30). The package is named for the
repository, not for MLPerf Storage: nothing in it is specific to the working group's process
(`PROJECT_BRIEF.md` §8). An authoring script constructs
the AST of `schema/abstract-ast.schema.json` by running once; the calls that look like I/O are
declarations. The AST is the only thing the Rust runner executes and the only thing an author
publishes with a hash. Nothing here runs on a client node.

```
builder/
  aeiou/     the package: nodes, dists, units, builder (Workload, Cursor), validate, emit, hermetic,
             cli, params (parameter files, `aeiou-params`), formats (the format classes), datagen
             (`aeiou-datagen`, deprecated, §6) and coord (its coordinator protocol), header
             (`aeiou-header`, §6), trace (`aeiou-trace`, §7), catalog (`aeiou-catalog`, §8) and
             describe (its descriptions), options and usage (the runner's option layers and
             usage frame), and the ports of the runner's definitions it needs: rng, pattern, framing
  tests/             pytest: every abstract builds, matches its committed AST, the discipline holds;
                     the two checkers refuse alike; the parameter files fit their abstracts; the
                     format classes write files the libraries read back and the runner executes to
                     the dry-run fingerprint, and `aeiou datagen` writes the same bytes; the trace
                     metrics against hand-written traces and against the runner under `strace`; the
                     kit scripts; the catalog; the manual pages against `--help`
  pyproject.toml     dep: jsonschema; extras `test`, `formats` (pyarrow, h5py, numpy, crc32c,
                     xxhash), and `s3` (obstore); `aeiou-build`, `aeiou-params`, `aeiou-datagen`,
                     `aeiou-trace`, `aeiou-catalog`, `aeiou-header` entry points
```

```
./dev.sh setup && cd builder     # the venv (and the runner) at the checkout's pins (DESIGN_REVIEW.md §3.82, §3.83)
.venv/bin/aeiou-build --hermetic --twice $(find ../workloads -name '*.py' -not -path '*/kit/*' -not -path '*/lib/*')   # each AST beside its script
.venv/bin/pytest
.venv/bin/aeiou-build --check $(find ../workloads -name '*.py' -not -path '*/kit/*' -not -path '*/lib/*')     # drift check (CI)
.venv/bin/aeiou-params check ../workloads/model-loading/safetensors-load/safetensors_load.ast.json ../workloads/model-loading/safetensors-load/params/synthetic.params.json
.venv/bin/aeiou-catalog check --workloads ../workloads --runner ../runner/target/release/aeiou   # the catalog (CI)
```

The authoring scripts and their ASTs live under `workloads/` (`DESIGN_REVIEW.md` §3.66), one
directory per I/O mechanism.

## 1. Writing an abstract

```python
from aeiou import KiB, MiB, Workload, gpu_id, lognormal, mixture, none, st_blksize

w = Workload("file_per_sample", doc="…")
P = w.P
w.param("batch", kind=int, unit="count")                 # required: each use case gives it
w.param("step_time", kind=int, unit="ns", doc="[measure]")
w.params(workers=8, prefetch=2, steps=500, sync_every=100)   # several, each with its default
w.param("samples", 50_000_000, unit="count", scale=True)   # sized per site by a submission
w.param("ratio", 1.0)                                    # a default fixes the kind: a float's (1 an integer's)
w.param("hdr_read", st_blksize(of="train", fallback=1 * MiB), unit="bytes")   # what the storage reports
w.param("reuse", mixture((0.55, none), (0.45, lognormal(median=40, sigma=1.2, min=1))))

train = w.dataset("train", pattern="train/{id div 1300:05}/img_{id:09}.jpg", layout="whole", access="map",
                  count=50_000_000, size=lognormal(median=110 * KiB, sigma=0.45), seed=0x5eed_da7a)
ckpt = w.namespace("ckpt", pattern="ckpt/step_{step:06}/__{rank}_0.distcp",
                   fields={"step": int, "rank": int}, size="as_written", seed=0x5eed_da82)

with w.actor("gpu") as gpu:                              # count defaults to the reserved `replicas`
    with gpu.loader("batches", workers=P.workers, prefetch=P.prefetch, batches=P.steps) as worker:
        with worker.loop("j", P.batch):
            f = worker.let("f", train.consume())         # position = gpu + G·(b·batch + j)
            worker.open(f, "RDONLY|CLOEXEC")
            worker.read(f, P.hdr_read, repeat="until_eof")
            worker.close(f)
    with gpu.phase("train"), gpu.loop("step", P.steps) as step:
        gpu.take("batches")
        gpu.compute(P.step_time)
        with gpu.every(P.sync_every):
            gpu.barrier("global")
        with gpu.when(gpu_id == 0):
            c = gpu.let("c", ckpt.object(step=step, rank=gpu_id))
            gpu.open(c, "WRONLY|CREAT|TRUNC", mode=0o644)
            gpu.write(c, 1 * MiB, repeat=16)
            gpu.fsync(c)
            gpu.close(c)

if __name__ == "__main__":
    w.write()                                            # <name>.ast.json, validated, with provenance
```

A parameter (contract 0.11, `schema/README.md` §1, `DESIGN_REVIEW.md` §3.78) has a default,
the value of a real fact of the layer that sets it (a library's chunk size), or is
**required**: `kind=int`, `float`, `bool`, `str`, `Dist`, or `list[int]` and the like, and no
default, for a value that varies with every use case (the job's batch and step time), so a run
that forgets it is refused instead of running another job. `scale=True` marks what a
submission sizes per site. `st_blksize(of=NAME, fallback=BYTES)` is a default the storage
reports: `aeiou run` reads it by `stat` of the dataset's first file or (contract 0.12) of a
namespace's, an input one's first object or a probe file in an output one's root (a shard's
`BufferedWriter`, `dcp_save`'s `buf`), `aeiou dry-run` takes it with `--st-blksize`,
`fallback` where the storage reports none. A parameter's name never
has a dot (an identifier), so it never takes a runner fact's or result's name.

**Declarations** on the `Workload`: `param(name, default, unit=, doc=, cli=)` or
`params(**defaults)`; `dataset(name, pattern=, layout=, access=, count=, size=, seed=,
samples_per_file=, chunk=, slot=, format=, inventory=)` (contract 0.8, `DESIGN_REVIEW.md` §3.72: `layout`
`whole`, `chunked` with `chunk`, `compound` with `samples_per_file` and optionally `format`,
`array` with `slot` and a pattern without fields; `access` `map`, `stream`, or `indexed`; the
builder refuses what V20 and V21 refuse, and `consume()` on an `indexed` dataset; `regions()`
is gone, an array being `dataset(…, layout="array", access="indexed", slot=…)`; contract 0.9,
§3.73: `inventory={"name": "inventory.txt", "entry": P.inv_entry}` declares a consumed dataset's
file list, refused as V22 refuses; contract 0.10, §3.75: a pattern's divisor may name a
parameter declared before it with an integer default, `{id div files_per_directory:05}`, refused
as V23 refuses; the training abstracts' layout parameters are `samples`, `samples_per_file`, and
`files_per_directory`, `schema/README.md` §2; also `protocol=` and `doc=`); `namespace(name,
pattern=, fields=, size=, seed=, input=, same_run=, state=, protocol=, doc=)` (`state=True`, contract 0.38: made before the run by `aeiou datagen` as the history before time zero leaves it, changed by the run, V42); `actor(name, count=, doc=)`. `w.P.x` is the parameter reference;
`P.xs[t]`, `P.xs.len`, `P.xs.sum` index and reduce a parameter array (a table is several
parallel arrays).

**Handles**: `ds.file(id)`, `ds.dir(id)`, `ds.inventory()` (the dataset's inventory, contract 0.9), `ds.consume()`, `ds.pick(dist=None)`, `ds.count`,
`ds.dirs`; an `array` dataset's single file is `ds.file()`; `h.size`, `h.offset`, `h.unit`,
`h.chunks`, `h.chunk(k)`, `h.container`; `ns.object(**fields)`; `ns.name_matches(glob, **fields)`,
whether the name (the path's last component) of the object `fields` name matches `glob` whole
(contract 0.43, V51, `IO500_REGISTER.md` G33): True or False when every field is a literal (the
name formatted as the runner formats it), else a `name_matches` node the runner tests on the name
it formats; `ns.name_contains(text, **fields)`, whether it holds `text`, find's `-name "*TEXT*"`
(brief item 88's A5, G12), the glob `*TEXT*` with a special character written `[*]`, True where
`text` stands in a literal part of the name (~~an expression over its integer fields' decimal
digits, refused where arithmetic cannot decide~~, until contract 0.43). Bind a handle with
`cursor.let(name, h)` before using it in ops when the same sample must flow through several
ops (a `let` is the way to use one positional draw twice).

**Statements** on a cursor: `let`, `draw(name, dist)`, `ref(name)` (a binding defined later in
the loop, for `x @ i` chains), `loop(index, to, start=, step=)` yielding the index,
`parallel(index, width, join=)` and `loader(name, workers=, prefetch=, batches=, ordered=)` yielding a
sub-cursor with `.index`, `channel`/`put`/`take`, `barrier(scope)`, `compute(ns)`, `when(test)`
/ `otherwise()`, `every(n)`, `choose(name)` with `.arm(weight)` (library since 2026-11-22: a draw of the arm's index bound to `name`, an `empirical` over the weights, and a `cond` an arm; the contract's `choose` node is no longer emitted), `phase(name)`, `trace(file, sha256)`, and the
~~eighteen~~ ~~nineteen~~ twenty ops (contract 0.14; `access` since 0.42): `open(f, "RDONLY|CLOEXEC", mode=, expect=)`, `close fstat stat fsync fdatasync
unlink`, `access(f, "F_OK" | ("R_OK", "W_OK"), expect=)` (contract 0.42, 2026-12-15, V50), `read(f, len, offset=, repeat=, expect=)`, `write`, `lseek(f, off, "SET|CUR|END")`,
`ioctl(f, "TCGETS")`, `fadvise(f, "WILLNEED", offset=, len=)`, `truncate(f, len)` (by path,
2026-11-02), `ftruncate`, `fallocate(f, len, offset=, mode=("KEEP_SIZE", "PUNCH_HOLE"))` (the
mode 2026-11-02, refused by V29 as the kernel refuses it), `mkdir`, `rmdir`, `rename`, `readdir`.
Since contract 0.15 (2026-11-12, `DESIGN_REVIEW.md` §3.99, provisional until a second workload
uses them): `with c.timeline(name) as tl:` (lanes planned together, V30) with `c.publish(tl,
key=value, ...)`, the expressions `tl.published` and `tl.entry(n, key)`, and `parallel(...,
join=False)` inside it; `c.array(name, count, index, value)`, `value` an expression or a
function of the index, returning an array read by `arr[k]` and `arr.len` (V32); and
`c.ref(x).prev(init)`, the value `x` took in the previous iteration of its loop (V31). The
builder refuses at construction what it can see (a timeline in a timeline, `join=False`
outside one, an array in a loop or named as a parameter); `check.py` the rest.
Since contract 0.16 (the same day, brief item 75, provisional likewise): the `seq` functions
`fresh(n)`, `shared(id, n)`, `prefix(s, k)`, `cat(a, b)`, `seq_len(s)`, and `chunk_key(s, chunk,
per)` (a sequence is not a number: `+` on one is refused by V27, use `cat`);
since contract 0.42 (2026-12-15, V49): `permute(gen, *, n, seed, at)`, the `at`-th value of the
generator's permutations of `0..n`, `"ior_lfsr"` IOR's LFSR (an unknown generator, a literal `n`
below 1, or a literal `at` below 0 refused at the build; `ior_easy.py`'s `ior_easy_rnd4k` reads
IOR's random offsets with it); and `field(name)`, in a namespace's `content=` alone, the written
object's integer field (V48; `md_workbench.py`'s objects carry the words of the rank their names
hold, `field("rank") * 2**32 + signature + word()`);
since contract 0.43 (2026-12-17, V52): `table(at, *, from_=None, keys=None, values=None,
default=...)`, a value looked up by the band (`from_`, lower bounds not decreasing) or the key
(`keys`, increasing) that holds `at`, over a parameter array (`P.edges`) or a list of integers and
parameters; `values` one an entry, expressions, distributions (a `draw` of a table of them is a
draw from the chosen one), or handles; without them the entry's place (for `from_`, the number of
bounds at or below `at`); `default` the value of a miss, required where one can be and refused
where none can (the KV generator's bands, its classes' distributions);
~~`c.timeline(name, caches={"lm": [tier("disk", lru(), capacity=..., unit="bytes"), ...]})`, a
`tier(name, evict="none"|"lru", capacity=None, unit="entries"|"bytes")`~~ ~~`tier(name,
order=None, capacity=None, unit="entries"|"bytes", full="skip"|"wait"|"fail")` (contract 0.18)~~
`c.timeline(name, caches=[disk, ...])`, each a cache object `disk = cache("disk", lru(),
capacity=..., unit="bytes", full="skip"|"wait"|"fail")` (contract 0.29, below: a cache is one
layer and `tier(...)` is gone) checked as it is made; and ~~`c.lookup(cache, tier, seq, per, bind, size=None, hold=None)`~~ ~~`c.lookup(cache, tier, keys, bind, size=None, hold=None)`~~ `c.lookup(cache, keys, bind, size=None, hold=None)`,
returning the binding of the leading keys held (V33; library since contract 0.23, below). The builder refuses a `lookup` outside a
timeline ~~and a cache without tiers~~.
Since contract 0.17: `tl.group(g)`, a group of the timeline's entries, with `.published` and
`.entry(n, key)` counted within it, and `c.publish(tl.group(g), ...)` putting an entry there.
Since contract 0.18 (the same day, brief items 72 and 75): a tier's `order`, a list of integer
expressions over `cached(attr)` (`stored`, `touched`, `freed`, `hits`, `pos`, `size`) and
parameters, least evicted first (`lru()` is ~~`[cached("touched")]`~~ `[cached("touched"), cached("pos")]` since contract 0.23, when a statement's keys came to share one event; vLLM's free queue
`[cached("freed"), -cached("pos")]`), never a held entry; `full`, what a store finding no room
and no victim does; `c.timeline(..., resources={"slots": 16})`; `c.acquire(resource, n, hold)`
and `c.release(hold)` (V34); a `lookup`'s `hold`; and `now()`, the lane's planned time (V30).
Since contract 0.37 (2026-12-03, V41; brief item 83 (i)'s stage 3): `c.compute(ns,
recompute=r)`, in a timeline alone, `ns` the demand part and `r` the time recomputing what
storage did not give, which may read what the run found and moves the planned clock alone;
`demand_now()`, the lane's demand clock (its planned time with every op and wait taking none
and a recompute none), the cut at the end of a judged window written as `with
c.when(demand_now() < W + M):` around each step; and `c.timeline(..., window={"history": H,
"warmup": W, "measured": M})`, nanoseconds of the demand clock, parameters and literals, the
lanes starting at −H and a measured group judged when its demand-clock start lies in [W, W +
M]. The builder refuses a `recompute` outside a timeline and a `window` with other keys or
without `warmup` and `measured`; the checker, an `ns` in a timeline that reads what follows the
run.
The builder refuses `acquire` and `release` outside a timeline, an unknown `cached` attribute,
and an `order` or `full` with no capacity.
Since contract 0.19 (2026-11-13, `DESIGN_REVIEW.md` §3.99, the note "Contract 0.19 proposed"):
~~`tier(..., evict=timed(every, when, count), on_evict=(lanes, fn))`, timed eviction with
`when` and `count` over `tier_attr("used")` and `tier_attr("entries")` (LMCache's rule:
`timed(10**9, tier_attr("used") * 10 >= cap * 8, max_(1, tier_attr("entries") * 2 // 10))`)~~
`cache(..., evict=lambda me: timed(every, when, count), on_evict=(lanes, fn))`, timed eviction
with `when` and `count` over the cache's own `me.used` and `me.entries` (contract 0.29,
below; `tier(...)` and `tier_attr` until then),
and an eviction body that `fn(b)` writes on the builder `b`, where the timeline stands, with
`victim()` the evicted entry's key (V35); `c.probe(cache, tier, seq, per, frm, bind)`,
`c.touch(cache, tier, seq, per, frm, count, *, chunks=None)`, and `c.store(cache, tier, seq,
per, frm, count, size=None, bind=None, *, chunks=None, present=None, taken=None)` over a range
of chunks, or over the chunks whose indices an array holds (`chunks`, an `ArrayRef` or a name);
`present="renew"` stores again what the tier holds, and `taken` names the array of the indices
the store stored, returned as an `ArrayRef` (a pair `(Ref, ArrayRef)` with `bind`) (V33). The builder refuses them outside a
timeline, an `evict` with no capacity or order, an `on_evict` with no order ~~, and an unknown
`tier_attr`~~. (The signatures of `probe`, `touch`, and `store` in this paragraph are contract 0.19's; 0.23 and 0.29, below, changed them.)
Since contract 0.20 (2026-11-13, `DESIGN_REVIEW.md` §3.99, the note "The run side of
timelines"): `c.timeline(..., workers={"store": (lanes, staging)})`, a timeline's store workers;
`with c.submit("store"):`, a body run on a worker lane at this lane's planned time (its ops
those it would issue here, so the fingerprint does not move); and ~~`with c.span("load"):`~~ `with c.group("main_load", measure="load"):` (contract 0.36, `span` retired), the
part of a lane whose D a run measures (V36). The builder refuses a `submit` or `span` outside a
timeline, a `submit` naming workers its timeline does not declare, a span inside a span, a
`compute`, `parallel`, `acquire`, or a store that touches (a `lookup`) in a span, and in a `submit` body anything but ops
and the statements around them (what V35 bans in an eviction body, and `submit` and `span`).
`with c.submit("store", join=True):` (contract 0.26, 2026-11-23) is a body the span it stands
in waits for, with that span's lane: a request's lookups and loads that workers carry while it
waits; its reads draw on the staging the span names. The builder refuses it outside a span, and
an abstract with one carries 0.26.
`c.holds(cache, keys, bind)` (contract 0.28, 2026-11-23; ~~`c.holds(cache, tier, keys, bind)`~~ until 0.29) binds the indices of a key range
whose keys a cache holds, every one, and returns a `SetRef`: an `ArrayRef` (`[k]`, `.len`) with
`.run(frm)`, its leading run from `frm`, and `.below(bound)`, how many of its elements are less
than `bound`. `c.union(bind, a, b, ...)`, `c.intersect(...)`, and `c.minus(...)` (the first less
all the rest) combine `SetRef`s into another. A lookup is written from them, its rules the
script's own lines (`lmcache_local_disk_tiered_g4`: the hit is `union(...).run(h2)`, G3 loads
`minus(s3, s2)`, G4 `minus(s4, s2, s3)`, each cut at the run with `.below`; the single-tier abstract the same with one adapter, since brief item 70). `chunk_keys(seq,
per, chunks=arr, count=n)` takes the first `n` of an array's chunks. ~~An abstract with a `holds`
or a set carries 0.28.~~

The storage's answers (contract 0.34, 2026-12-02, rule V39; brief item 84's stage 2), in a
timeline of `order="run"`. `with c.answered(index, count, workers, bind=..., plan=None, frm=None)
as (k, got):`, directly in a `span`'s block, is a body run once a key on the workers, `k` the key;
`got`, the `SetRef` of the keys whose every op declaring `expect` succeeded, is read after the
span. `plan` (a `SetRef`) is what a dry run with no log of a run takes as present, every key when
it is None; a failed `open` skips the ops on its handle. `with c.answer(lambda: c.stat(f,
expect=["ENOENT"]), errno="ENOENT", plan=...):` issues one op and walks the block when its answer
matches, and `with c.otherwise():` directly after it when not; a dry run with no log takes the
truth `plan`. `b.keep()` in a cache's `on_evict` body (the cache with timed eviction) keeps the
victim in its place, to be taken again: under `answer` on the storage's answer, under `when` on a
parameter (`lmcache_local_disk_tiered_g4`: G4's lookup, its loads, a store's `stat` of each rank's file,
and its unlinks).

`with c.group(name):` (contract 0.35, 2026-12-02, rule V40; brief item 87) writes its block as
one statement of the enclosing body: a draw is keyed by its statement's place, so the statements
after the group keep their draws whatever the block writes, and a draw in it is keyed by `name`
and its place within it, wherever the group stands. What the block binds is read after it, as
inline statements' bindings are. Wrap a helper's statements in one when what it writes varies
with the abstract it builds (`lmcache_local_disk_tiered.py`'s `chunk_ops`, whose G3 and G4 paths
write different statements, is one, `tag + "chunk"`, in both abstracts); `name` names one group
in the abstract.

~~`c.used(cache, tier, bind)` (contract 0.27, 2026-11-23) binds what a tier holds, in its unit,
at the lane's planned instant, and returns the `Ref`; nothing is changed. It is what a lane
decides by as an application's allocator does (`with c.when(n <= capacity - f):`), and an
abstract with one carries 0.27.~~ (An expression of the cache object since contract 0.29: `g2.used`.)

**A node's timeline** (contract 0.31, 2026-12-01, brief item 84; `DESIGN_REVIEW.md` §3.100,
the note "Item 84's contract: designed and approved"). `cache(..., count=N)` declares N members,
each a cache of its own named `g1[i]` by `holds`, `touch`, `store`, `probe`, and `lookup`, its
fill `g1[i].used` and `g1[i].entries` (the cache itself names member 0); a resource's value in
`timeline(resources=...)` may be `(capacity, count)`, its member named by `acquire(..., index=i)`;
in an `on_evict` body `member()` is the member its victim was evicted from, beside `victim()`.
`parallel(index, width, start=, step=)` runs its index over `start + step × k` (the document's
`from` and `step`); `timeline(..., keyed="lanes")` keys its lanes' draws and demand with
instance 0's id on every instance. The KV abstracts: ~~`actor("node", count=P.nodes)`, sessions
`parallel("sess", ..., start=gpu_id, step=P.nodes)`, a session's engine `(s.index // nodes) %
copies_node` and its server that mod `servers_node`~~ since item 85's stage B (2026-12-01)
`actor("node", count=NODES)`, `NODES` the replicas over the copies a node (`max(1, gpus_node //
(tp × pp))`), a node's sessions `parallel("sess", copies × P.sessions_copy, start=gpu_id × copies
× P.sessions_copy, step=1)`, a session's engine `s.index // sessions_copy` less the node's first
copy and its server that mod `servers_node`, both expressions of its index.

Since contract 0.29 (2026-11-23, brief item 82 stage 2; `DESIGN_REVIEW.md` §3.100, the note
"Contract 0.29"): **a cache is an object, and one layer.** `g2 = cache(name, order=None,
capacity=None, unit="entries", full="skip", evict=None, on_evict=None)` makes it (what
`tier(...)` took, which is gone with `tier_attr`), and `c.timeline(name, caches=[g1, g2, g3])`
declares it; two layers of an application are two caches. Its fill is two expressions,
`g2.used` (its entries' size in its unit) and `g2.entries` (`used: g2` and `entries: g2` in the
document), read on a lane where they stand: `room = c.let("room", cap - g2.used)`. A rule
reads its own cache's fill, so `evict` is given as a function of the cache: `evict=lambda me:
timed(10**9, me.used * 10 >= cap * 8, max_(1, me.entries * 2 // 10))` (LMCache's). The
statements stay the cursor's and take the object: `c.holds(g2, keys, bind)`, `c.touch(g2,
keys)`, `c.store(g2, keys, size=None, *, present=None, hold=None, found=None, taken=None)`,
`c.lookup(g2, keys, bind, size=None, hold=None)`. `c.probe(g2, keys, bind)` is library now, as
`lookup` is: one `holds` whose array is named `bind`, and the expression `run` of it from the
range's first index, which it returns (bind it with `c.let` to name it; inline, it is read
wherever it is written). Gone: a probe over a list of tiers (write `c.union(...)`.run(...)` and
`c.minus(...)`, as `lmcache_local_disk_tiered.py` does), `c.used`, a store's `bind` (a
`c.probe` after the store), `present="renew"`. Refused as written: a statement naming a cache
by a string, a cache its timeline does not declare, the same cache twice in a timeline's
list, an `evict` that is no `timed(...)`. Refused at `build()` by the checker: a fill read
where no timeline declares the cache, in another cache's rule, in an `order`, or in a
`submit`'s or an eviction's body. The contract's floor rose to 0.29 with this, so every
abstract carries 0.29 until the next addition.

Since contract 0.30 (2026-11-29; brief item 83 (i); `DESIGN_REVIEW.md` §3.100, the note "The
planner fed by the run: designed and approved"): `c.timeline(name, ..., order="run")` is a
timeline whose lanes are stepped in the order of the run, a lane's clock after an op the time
the op completed, so what its caches hold when a lane asks follows the storage under test;
`order="plan"`, the default, is every timeline until now and is not written, so an abstract
without `order="run"` keeps its document and carries 0.29, and one with it carries 0.30. A
dry run with no log of a run steps either as the plan. The runner's side is built under a
run (`aeiou run --results PREFIX`, its log in the run's `order/`) and its replay (`aeiou dry-run --order RUN`;
`runner/REFERENCE.md` §2). `c.demand(name=value, ...)` (contract 0.30, V37) states what a lane
of a timeline asks at that point, integers by name, emitted in the order of the names; it
issues nothing, and its hashes sum to the demand fingerprint the dry run prints and `aeiou run
--expect-demand` checks. Outside a timeline, or with no values, it is refused when called; a
value that reads what follows the run (a cache's `used` or `entries`, `now`, what a `holds`,
a `set`, or a store's `found` or `taken` bound, a `let` computed from one) by the checker.
Since contract 0.39 (2026-12-04, V43 and V44): `with c.group(NAME, measure=m, key=k, close=c):`
in a timeline makes the instances of `m` on a lane with one key one instance, from the first to
the end of the one where `close` holds, what stands between them in it; a key begins again once
closed, so `key=0` with `close` the step that ends a turn measures every turn of a lane (the KV
generator's `turn`). The builder refuses `key` without `close` or the other way, either on a group
with no `measure`, and either outside a timeline; the checker one that reads what follows the
run. `c.count(name, n=1)` adds `n` to the run's counter `name`, in a timeline alone, which may
read what follows the run (a load skipped for want of room), reported after the run as
`result.count.NAME` and `.judged`, in neither fingerprint. ~~Put a count last in a group, or after
every draw of its body, so that adding one moves no draw.~~ (Since contract 0.40 a statement added
anywhere moves no draw, below.)

**Callouts, the run's clock, and content (contract 0.41, 2026-12-14; brief item 88).**
`c.hook(name, scope="instance")` calls out `sync` (sync(2)) or `drop_caches` (what `aeiou run
--drop-caches` does) here, by each instance, once a host (`"host"`), or once for the run on
instance 0's host (`"run"`), a command the person running may bind in its place (`aeiou run --hook
NAME=COMMAND`). `clock()` is the run's clock in nanoseconds from its start (0 in a dry run), and
`c.emit(name, value, reduce)` reports `value` as `result.emit.NAME`, reduced over every
instance and host by `"min"`, `"max"`, `"sum"`, or `"hist"`; a clock's value reaches only an
emit, through `let`s, added and subtracted (`t1 - t0`, a duration; `t0`, an instant, `min` or
`max` alone), which the checker holds (V46). Neither stands in a timeline. `wl.namespace(...,
content=word)` makes every write to it carry the instance's words, `word` at `word()` = i,
IOR's buffer being `content=gpu_id * 2**32 + 7 + word()`; never with `input`, `state`, or an
object store (V48). `P.hosts` and `P.host_ranks` read the run's hosts (`--ranks`) and the
instances on host 0, `ceil(replicas / hosts)`, which no abstract declares.

Since contract 0.40 (2026-12-04, brief item 91, V45): a document whose actors' bodies hold a
draw, `pick`, or `fresh` carries `sites: "binding"`, written by the builder: each such draw is
keyed by the name of the `let` or `array` whose value holds it and its place in that value, not
by its place in the document, so a statement added, removed, or wrapped around it moves no
value. A draw in a body outside a binding's value is refused (`c.compute(draw(d))`, a
distribution or a `Dist` parameter passed inline to `compute`, `ds.pick()` in an op, a `fresh`
in an op's key): bind it, `c.compute(c.draw("think", d))`, `f = c.let("f", ds.pick())`, and
read the name. A binding's name is then its draws' identity, so name it for its purpose and
never from a count of calls before it: a helper that numbers its bindings by a counter (the KV
generator did, `q%d`) renames every later one when a call is added, the same weakness one level
up, which no checker can see; take the name from the caller's tag and the purpose (the KV
generator's `inv(c, N("keep_t"), ...)`). `aeiou-catalog write --same-plan` holds an edit meant to
move nothing to it (§8).
Since contract 0.24 (2026-11-22, the note "Suggestion 4 built"): `with c.span(name):` (since contract 0.36 `with c.group(NAME, measure=name):`) outside a
timeline, the elapsed time of its body each time it is entered (a model's load, a checkpoint's
write, one query), around ops and a joined `parallel`; the builder refuses a `staging` there and a
`compute`, `barrier`, channel, `loader`, `timeline`, or `trace` in it. A script names no contract
version: the builder stamps the lowest that holds what the abstract uses (brief item 80), so
~~an abstract with such a span carries 0.24 and one without 0.23~~ every abstract carries 0.29 since the floor rose to it (2026-11-23). Wrapping statements that
hold a draw in a span moves the draw's site, and so the fingerprint, as any wrapping does.
Since contract 0.23 (2026-11-22, `DESIGN_REVIEW.md` §3.100, the note "Suggestion 1 built") the
cache statements take a key range, made by one of two library functions: `keys(index, count,
key, frm=0)`, `key` a function of the index (`keys("j", 4, lambda j: j * 7)`), for keys of
any origin; and `chunk_keys(seq, per, frm=0, count=None, *, chunks=None, ~~index="j"~~
index=None, clip=True)`, the keys of a bound sequence's whole chunks, cut at its end as the runner cut them
until 0.22 (the `min` and `max` are written into the range; `clip=False` leaves them out), or
of the chunks whose indices an array holds. Since contract 0.33 (V38, brief item 86) a key
range's `index` is a name like any other, bound once in the abstract: `chunk_keys` with no
`index` is named where it is used, `j` or the first `j_N` the abstract has not bound, so one
range can serve several statements; a range named by its caller (`keys`, or `chunk_keys(...,
index=...)`) serves one, and `rng.named("k2")` is the same range under another name for the
next. ~~`c.probe(cache, tier, keys, bind, *, held=None)`
(with `tier` a list of two or more tiers, contract 0.25, the leading run some tier of them holds,
and with `held`, a name a tier, the binding and one ArrayRef a tier returned as a tuple, each
array the run's indices that tier serves, a key going to the first tier listed that holds it;
an abstract with such a probe carries 0.25),
`c.touch(cache, tier, keys)`, and `c.store(cache, tier, keys, size=None, *, present=None,
hold=None, found=None, bind=None, taken=None)`, which returns the Refs of `found` and `bind`
and the ArrayRef of `taken`, those given, in that order.~~ (Their signatures since contract 0.29 are in its paragraph above: a cache object in place of a cache's and a tier's names, no list of tiers, no `bind`.) `c.store` returns the Ref of `found` and the ArrayRef of `taken`, those given, in that order. `c.lookup(...)` is one such store
with `present="touch"` and `found=bind`. Two things an author meets: the sequence is bound by
`c.let` first (its expression, written in the key, would be computed at every index, and a
`fresh` in it would be other blocks each time), and a `taken` of a store over
`chunk_keys(seq, per, chunks=t2)` holds indices into `t2`, so the chunk is `t2[t3[j]]`. The
builder refuses keys that are no key range, a `hold` on a store that does not touch, and an
unbound sequence.
Since contract 0.22 (2026-11-14) a `submit` body and an eviction body read no `tl.published`
and no `tl.entry(...)`, refused by the checker when the abstract is built (V35, V36): bind the
value with `c.let` before the `submit` and read that; `now()` in either is the body's planned
instant.
Since contract 0.21 (2026-11-14): `with c.span("load", staging="store"):` (since contract 0.36 `with c.group(NAME, measure="load", staging="store"):`), a span whose reads
draw on the store workers' staging while in flight, loads into the pool the pending stores hold;
the builder refuses workers the timeline does not declare.

**Expressions**: node arithmetic (`+ - * // %`, `ceil_div`, `min_`, `max_`, `-x`), comparisons
(`== != < <= > >=`), `&`, `|`, `~`, `when(test, a, b)` (arms may be expressions, distributions,
or handles), `draw(dist)`, `x.at(i)` for `x @ i`, `gpu_id`, `actor_count`. `/` is refused: say
`//` or `ceil_div`.

**Distributions**: `const uniform uniform64 normal lognormal empirical zipf hotset mixture`;
`none` is the null arm of a mixture. `zipf(s)` is the continuous envelope of r^-s, not a Zipf's
exact law: its first ids are less popular, by 23 to 29 % for s near 1 (`runner/REFERENCE.md` §2).

**Library draws** (functions over the nodes above, nothing of the contract; `ARCHITECTURE.md`
7.1): `quantile(c, name, table, widths, at=0, points=1 << 16)` draws from a piecewise-linear
quantile table, what a fit of a trace produces. `table` is an array parameter holding the
values at the edges of `len(widths)` segments from index `at` on; a segment is drawn in
proportion to its width (an `empirical`, bound as `name_s`), a point uniformly among `points`
in it (`name_f`), and the value interpolated in integers is bound as `name`. Nothing in it is
floating-point. `quantile_at(seg, point, table, at, points)` is the interpolation alone, for a
segment and a point drawn apart (an array's element). The tiered KV abstract's about forty
fitted draws are these (since 2026-11-15; its AST hash unchanged).

**Units**: `KiB MiB GiB TiB KB MB GB`, `ns us ms s minute`; plain ints, so `105 * ms` is an int.

## 2. The one discipline

Python control flow runs at build time and generates *structure*; cursor control flow runs at
execution time and generates *iterations*. A symbolic value has no truth value, cannot be
iterated, and cannot be converted to an int: `for j in P.batch`, `if step % 500 == 0`, and
`range(P.steps)` raise a `TypeError` naming `cursor.loop` / `cursor.when`. Nor has it text:
`f"run{i}"` raises one too (since 2026-12-29; it had put the node's repr in the abstract, one
name for every iteration), and `repr()` prints it. Python loops are
still the right tool for generating four similar actors, a `choose` from a table, or the seven
fixed syscalls of a Python `open()`. The lint refuses three or more identical statements in a
row (a hand-unrolled iteration); `Workload(..., lint=False)` allows it.

Sugar that never reaches the AST: `every(n)` (a `cond` on `mod`), `repeat=n` on `read`/`write`
(a `loop` with a generated index `rep`, so a drawn length is re-drawn per repetition),
parameter tables (parallel arrays), `draw(name, dist)`, unit multipliers, and any helper
function an author writes over nodes (`chunks(f)` in `workloads/input-pipeline/map/npy-per-sample/npy_per_sample.py`).
`x @ (i − d)` is spelled `cursor.ref("x").at(i - d)`; `recent` is not a construct.

Namespaces are always explicit (`w.namespace(...)` then `ns.object(...)`); the paper form's
`file("literal/pattern")` is not offered, since a namespace needs a seed and a size rule and
those belong in one place.

## 3. What fails where

| At construction (one line, with the script's line; a traceback when the script is run by `python` itself) | At `build()` / `write()` (schema + `schema/check.py`) |
|---|---|
| Python control flow over a node; `/`; callables or foreign objects in a node | every rule in `schema/README.md` §4, on the emitted AST, with JSON-pointer paths |
| unknown flag, errno, ioctl, whence, unit; duplicate flag; `replicas`, `gpus`, or an author's `tp` or `pp` as a param (the builder declares `tp` and `pp`, contract 0.32) | unresolved names (a `ref` never bound, an unknown dataset) |
| `x @ e` on a binding of the same loop body (itself included) unless `e` is `i - d` with `d` provably ≥ 1: a literal, a draw with that minimum, or `add` of such a term and one provably ≥ 0 (a `mod`, a loop index, a draw with minimum ≥ 0; contract 0.5; a required parameter passes and its value is judged when given, 0.13) (V3) | `consume` outside any loop, a second `consume` of one dataset, or a `consume` under a loop, `parallel`, or `loader` whose count varies with an enclosing loop (V6) |
| `until_eof` on an `as_written` object through a different binding (V4) | AST size |
| index shadowing; `every` outside a loop; channel not declared; namespace fields vs pattern | |
| three identical sibling statements (lint) | |
| a write, truncate, unlink, rename, or write-mode `open` on a dataset handle (V12); a pattern component beginning with `.aeiou`, two datasets sharing a root, a namespace inside a dataset root (V13) | the same rules, on the emitted AST |

The builder keeps no second copy of the rules: `validate()` loads `schema/abstract-ast.schema.json`
and `schema/check.py` from the repository (or `$AEIOU_SCHEMA_DIR`) and runs them on the emitted
dict. The wheel carries `schema/` inside the package, copied when it is built (`pyproject.toml`,
force-include; 2026-12-29: before that a release's `aeiou-build` refused every script unless
`$AEIOU_SCHEMA_DIR` was set). The Rust validator must reject everything they reject.

## 4. Reproducible builds

`aeiou-build` implements techniques 4–6 of `GRAMMAR_OPTIONS.md` Option D:

- **One namespace** (contract 0.33, rule V38, 2026-12-02; brief item 86, `DESIGN_REVIEW.md`
  §3.100, the note "One namespace: a name is bound once in a document"). A name an expression
  reads is bound by one statement in the abstract, across actors and bodies (`schema/README.md`
  V38), and the builder refuses a second where it is made: "`x` is bound already, by the let
  at script.py:LINE: a name is bound once in an abstract (V38)". The names the builder makes
  itself are numbered across the abstract: an integer repeat's loop `rep`, `rep_1`, ...; a key
  range with no `index`, `j`, `j_1`, .... A helper that binds names takes a prefix from its
  caller, explicit, never mangled (parquet's `read_all(..., prefix=)`, the KV script's
  `sub_agents(..., pre)`). Before it runs a script, `aeiou-build` reads it with Python's `ast`
  (`builder/aeiou/scope.py`) and refuses one in which a function, lambda, or class body binds a
  name an enclosing scope binds ~~or that `from aeiou import *` brings in, or the module rebinds
  such an import~~, and one with a star import (2026-12-02): the host language's names, which no rule of the contract sees (stage B's `E`,
  rebound in a function over the module's step kind, moved the KV demand with no error).
  Comprehension variables and `_` are exempt. What it cannot see: a name read and never bound
  in the scope falls through to the module or to `aeiou`'s exports, so removing a local
  binding can silently make a read of it a read of `aeiou`'s `s` (seconds) or `ns`; found once
  while renaming the KV script, by reading it.
  ~~The committed scripts import with `from aeiou import *`~~ Since 2026-12-02 (the user's
  "replace the star import with explicit imports") each committed script imports the names it
  reads, `from aeiou import KiB, Workload, ...`, so a read of a name it neither binds nor
  imports is a `NameError` when it is built, never a unit; the examples here do the same. And
  since the same day (the user's "Add the restriction on "import *"") `aeiou-build` refuses a
  script with any star import, "line N: `from aeiou import *`: a script imports the names it
  reads"; the builder's own test modules, which `aeiou-build` never runs, keep theirs.

- **Canonical hash.** `sha256` of the canonical JSON (sorted keys, no whitespace, floats in
  `repr`, `provenance` removed); the same function as `schema/check.py`. The on-disk file is
  the same JSON pretty-printed, and its `provenance` block carries the hash. JSON is the only
  format on the contract (`schema/README.md` §1).
- **Provenance.** `generator: {script, sha256, git, builder_version}`, `python`, `lock`
  (`uv.lock` and its hash, when present), `built_twice_identical`, `ast_sha256`. `git` is the
  short HEAD with `-dirty` when the script has uncommitted changes; the script's own `sha256`
  is the exact identity.
- **`--hermetic`.** The script runs in a child `python -s -B` with a scrubbed environment
  (`PATH`, `PYTHONHASHSEED`, and `LANG` and `LC_ALL` set to `C.UTF-8`, only) and PEP 578 audit hooks that deny sockets,
  subprocesses, every write, and reads outside the interpreter, its packages, the schema,
  the script's directory, and its class's shared module (a path judged by the file it reaches, a
  `..` or a link in it worked out, since 2026-12-29: `../x` had been read), and, since 2026-12-30,
  looks at and listings of a path outside them (`os.stat`, `os.path.exists`, `os.listdir`, a
  `glob`), which had let a count of the build host's files into an abstract. What describes the
  host (`os.cpu_count`, `sched_getaffinity`, `sysconf`, `getloadavg`, `uname`), clocks (every `time.*` clock, `clock_gettime` included, `os.times`,
  `resource.getrusage`, `datetime.now`), entropy (`os.urandom`, `uuid`),
  and the unseeded `random` / `numpy.random` entry points (every module-level draw, and a
  generator made without a seed) are replaced with functions that raise `HermeticViolation`. The child returns the AST on stdout; the parent validates it again
  and writes the file. A script that exits (`sys.exit`, at any status) has failed, with or
  without this option, and the scripts after it are still built (2026-12-30).
- **A class's shared module (2026-12-14, brief item 88's A5, `IO500_REGISTER.md` G16).** A
  script at `CLASS/MECHANISM/SCRIPT.py` may import from `CLASS/lib/`, when there is one: the
  directory is on its import path, readable under `--hermetic`, and every module in it held to
  V38's naming check as the script is (an error names the module). Each script of one command
  sees its own class's alone (since 2026-12-30: a second class's script had been given the
  first's module of the same name). Nothing else outside the
  script's directory is readable, a sibling mechanism's included. The build lines above and
  `./dev.sh` pass no script under `lib/` (nor `kit/`). The provenance block names the script
  and its hash alone, not the shared modules': `--check`, which CI runs on every push, is what
  holds each AST to the code it was built from. `workloads/benchmarks/io500/lib/io500.py`
  holds IO500's phases, which `ior-easy`, `ior-hard`, `mdtest-easy`, `mdtest-hard`, and the
  suite build from, every name a piece binds prefixed by a `tag` so the suite holds each once.
- **`--twice`.** Two children with different `PYTHONHASHSEED` values; the hashes must agree.
  This catches set-iteration order, `id()`-based ordering, and the pid (which `--hermetic`
  leaves readable) without anticipating them
  (`tests/test_builder.py::test_build_twice_detects_hash_order_dependence`).
- **`--check`.** Rebuild and compare with the committed file's hash; CI runs it on every push
  so no committed `*.ast.json` under `workloads/` can drift from the script beside it.

Three don'ts for authors: iterate sets or dicts keyed by nodes, use `id()`/`hash()` for
ordering, read the environment or the clock. The harness turns each into an immediate error.

## 5. Parameter files (2026-09-30)

A script's `param` defaults are placeholders or one reference set; the fitted values of a
shape live in a **parameter file** (`schema/README.md` §8, `schema/params.schema.json`), so
the shape is published once and its parameter sets separately. `aeiou-params` is the helper:

```
.venv/bin/aeiou-params defaults ../workloads/input-pipeline/map/file-per-sample/file_per_sample.ast.json -o tsf.params.json --pin
.venv/bin/aeiou-params check ../workloads/input-pipeline/map/file-per-sample/file_per_sample.ast.json tsf.params.json
.venv/bin/aeiou-params safetensors ../workloads/model-loading/safetensors-load/safetensors_load.ast.json model-0000?-of-00004.safetensors -o llama.params.json --tp 8
.venv/bin/aeiou-params npz ../workloads/input-pipeline/map/npy-per-sample/npy_per_sample.ast.json corpus/train/00000/sample_00000000?.npz [-o corpus.params.json]
```

`npz` (2026-10-02) reads `framing` and `cd_len`, the two archive numbers `npy_per_sample`
takes as parameters, from real `.npz` files with the standard library alone, and compares
them with the abstract's defaults: it prints both, ~~exits 2~~ exits 1 (2026-10-04; 2 is the
suite's usage-error status, `runner/REFERENCE.md` §15) when they differ and no `-o` was given, and writes them as a parameter file with `-o`. It refuses archives that disagree with
each other, a compressed member, a member that is not first, and a zip64 end record, since
the abstract reads none of those shapes. The abstract reads an archive to its end, as a loader
of every member does where they are few (each of many is seeks, and under a small buffer reads,
that it lacks); one that takes the image and leaves the mask beside it stops at the
image's end. The archive cannot say which, so where more than 4 KiB and a hundredth of it lie
past the member the parameters are written and stderr says how much, the largest other members,
and what a load of the one member reads less (2026-12-31). Traced with NumPy on an array of 3.5 MB
and a mask of the same size under a buffer of 1 MiB: a load of both read 8,127,142 bytes, the
plan's; of the array alone 5,243,068. Archives smaller than the `min` of the abstract's sample size (1 MiB) are planned
and generated at that size, which stderr says too, with how many they are and their mean. Run it on a few files of any corpus before fitting
an abstract to a trace over it. `tests/test_formats.py` runs the same comparison against an
archive written in memory by the installed NumPy (`DESIGN_REVIEW.md` §3.53, §3.54).

`defaults` writes every default as a set to edit or fit; `check` applies the runner's rules
(declared names, no `replicas` or `gpus`, same kind as the default: scalar, array of the same element kind,
or distribution); `safetensors` reads real shard headers and emits `safetensors_load`'s tensor
table (`shard`, `off`, `bytes`, `split`, `rows`, `row_bytes`, `hdr_len`, `shards`,
`shard_bytes`, `tp`), deciding column- or row-parallel by tensor name (`--column`, `--row`,
Llama-shaped defaults) and marking the rest replicated; a `--tp` that does not divide a split
tensor's dimension is refused with the tensor named (2026-12-29), except a vocabulary's
(`VOCAB_RE`: `embed_tokens`, `lm_head`, and their other names), whose rows vLLM pads to a multiple
of 64 and shares, its last ranks reading fewer: its table is written where `--tp` divides the
padded rows, each rank's part equal to a byte, and stderr says vLLM's (2027-01-01);
Whisper's `decoder.embed_tokens`, told from OPT's by the encoder beside it, is whole on every rank
in vLLM, so it is refused, or named on stderr where `--tp` divides its rows. Files that hold
one model twice (those `model.safetensors.index.json` names beside others of the same names, dtypes
and shapes, or beside `consolidated*.safetensors` of the same dtypes and shapes, with an index or
without) are refused, since loaders differ in which they read; such a file that holds other tensors
is counted, and stderr says so (2027-01-01). Where a tenth (`WHOLE`) or more of the weight
matrices' bytes, the vocabulary's aside, match neither regex, stderr gives the share every rank is
planned to read whole and the largest such tensor (2027-01-01); aeiou-params(1) has the options for
Mixtral, OPT, and Mistral's own names. The runner takes the file with `aeiou run --params-file FILE` (repeatable; `--param` still wins).
`python -m aeiou.params` is the same program.

**`params_version` 2 and the lock** (contract 0.11, `DESIGN_REVIEW.md` §3.78, 2026-10-22).
Every entry of a file carries its state, `{"default": v}`, `{"locked": v}`, or `{"required":
true}`, and a file may hold a `run` table of the runner's identity options; `values_of(pset)`
is a set's values, `entry(e)` one entry's state and value. A **use case** is a case directory
whose `case.toml` lists, for each `[[run]]`, the abstract (`ast`) and its fragments (`params`,
a file or a list of them); `aeiou-params lock CASE [--rules FILE]` (`aeiou/lock.py`)
resolves it into `CASE/case.lock.json`:

```
.venv/bin/aeiou-params lock ../workloads/input-pipeline/map/npy-per-sample/cases/npy-8mib
.venv/bin/aeiou-params lock ../workloads/…/cases/unet3d-h100 --rules bench.rules.json -o bench-unet3d-h100.lock.json
```

The abstract gives each parameter its first state (its default, or required); the fragments
of one run combine by agreement, in any order (two that set a name to different entries are
refused, both files named); a rules file freezes by state (`defaults: locked`, `scale:
required`, `identity_options: locked`) and its constraints, infix text over `fact.` and
`result.` names (`lock.parse_constraint`), are copied in with their expression form. A case may
state constraints of its own (since 2026-12-01, brief item 85, E6: vLLM's startup check), a
`[[constraint]]` table in its `case.toml` with `expr`, `doc`, and `invalid` (true when its failure makes a run invalid, not a run that did not pass; contract 0.36's stage), over the same names and its
parameters, `param.NAME` (a number every run's abstract declares; never `replicas`, `gpus`, or a
parameter the storage reports, `lock.check_param_names`), copied in after the rules'. Refused, since
nothing would read them (`lock.check_case_keys`): a key in a `[[run]]` but `ast` and `params`; a
list or a table under a name that begins with `constrain` and is not `constraint`
(`[[constraints]]`), or under a slip of it (`[[contraint]]`) with an `expr`; and a `[[runs]]` with
an `ast` or `params`. Any other key of the top level is the case's own and passes. A lock
carries the case's `accelerator` and `model-architecture`, the attributes every result prints
beside the GPU shape, as `attributes`, those its `case.toml` states (since 2026-12-02, brief
item 85, E3, `lock.PRINTED`; not parameters, so never in the workload id). The lock
pins each run's abstract by its path below `workloads/` and its `ast_sha256`, keeps every
value's source, and records the fragments and the rules file with their hashes; it is
rendered one value to a line so its diff is a line per change, and it never carries a
version of the tool, so a release does not make every lock stale. `lock.stale(case)` says why
a committed lock is not the one its inputs make now; `aeiou-build` re-locks the committed cases
of every abstract it writes (`cli._relock`), and leaves a case without a lock to its author, and one
made with rules too, with a `FAIL` line and exit 1 (2026-12-30: made again without them, it lost them).
The runner computes a lock's workload id (`runner/REFERENCE.md`); the Python side never does,
so the id has one definition.

## 6. Format classes and `aeiou-datagen` (2026-09-30)

A dataset stored in a container format declares its class (`aeiou.formats`, `GRAMMAR_OPTIONS.md`
§6.4, `DESIGN_REVIEW.md` §3.28), and the class supplies the three things the two-contract
split assigns to the format: the **framing** (`schema/README.md` §2 *Container framing*, `layout` until contract 0.8; the
runner computes every offset from it and stays format-ignorant), the reader library's fixed
**protocol** as ordinary ops emitted on a cursor, and the **writer** that `aeiou-datagen`
uses. The loader's choices (access mode, how many shards a worker streams, projection, batch
composition) stay in the abstract.

```python
from aeiou.formats import tfrecord, parquet, hdf5, webdataset

shards = w.dataset("shards", pattern="train/shard-{id:05}.parquet", layout="compound", access="stream",
                   count=P.samples, samples_per_file=P.samples_per_file,
                   size=lognormal(median=P.sample_median, sigma=0.45), seed=0x5eed_da90,
                   format=parquet(rows_per_group=64, columns=(("image", "binary"), ("label", "int64"))))
with gpu.loader("shards", workers=P.cycle, prefetch=1, batches=ceil_div(P.steps * P.batch, P.samples_per_file)) as worker:
    s = worker.let("s", shards.consume())       # under `stream`, consume draws a shard
    shards.format.open_reads(worker, s)         # two fstats, the 64 KiB footer read (and the rest if larger)
    shards.format.read_all(worker, s)           # WILLNEED + one pread per coalesced run of row groups
    shards.format.close(worker, s)
```

| Class | Reader, access | Protocol (traced 2026-09-30 unless marked) | Layout constants |
|---|---|---|---|
| `tfrecord(xfer=256 KiB)` | `tf.data.TFRecordDataset`, `stream` | `stream(cur, f)`: open, positioned reads of `xfer` to EOF [verify: from source] | 12-byte row header, 4-byte row footer |
| `parquet(rows_per_group, columns, band_sample_bytes=None)` | `pyarrow.parquet.ParquetFile`, `stream` | `open_reads`, `read_all(columns=None, prefix="")` (its names begin with `prefix`, its WILLNEED pass's with `will_` after it, V38), `close`: fstat ×2, 64 KiB footer read, `fadvise(WILLNEED)` then one `pread` per range; adjacent row groups coalesce to ≤ 32 MiB; ~~a projection reads each run of adjacent projected chunks per group~~ and so do the chunks a projection reads, across a hole of up to 8 KiB, in a group and from one to the next (since 2026-12-30, RC5, pyarrow's `CacheOptions`, which the class checks; which chunks merge is worked out at the mean sample size) | 4-byte magic; page header 16 + 3 varints (probed), their widths the varint band of the chunk the mean sample size gives, or `band_sample_bytes` when the size names a required parameter (no mean at build time; a chunk outside the band is refused when written); footer declared with a margin and padded exactly; one binary column carries the sample |
| `hdf5(dataset, shape, dtype)` | h5py `f[name][i]`, `map` | `open_reads`, `read_sample`, `close`: fstat, eight metadata reads, one `pread` per row through the 64 KiB sieve | data offset probed with the `core` driver, the header from a sparse scratch file at write time; samples are fixed-size rows (`size` must be `const`) |
| `webdataset(members, xfer)` | CPython `tarfile` streaming, `stream` | `stream(cur, f)`: open, fstat, `ioctl`, `lseek`, `read(xfer)` to EOF | 512-byte member headers and alignment, 1024 footer, 10240 file alignment |

`spec(access, size, params)` is what `w.dataset(format=…)` calls; it refuses an access mode
the class does not support (V9) and records `class`, `reader`, `version` (the installed
library's, when a constant was probed from it), and `framing` with `writer` settings. The
probes write a one-row file in memory with the library; the libraries are the `formats`
extra and are pre-imported by the hermetic child. Arrow IPC, MDS, and Megatron are not
written yet (`DESIGN_REVIEW.md` §3.28 says why).

**Deprecated (2026-10-14, `PROJECT_BRIEF.md` §6 item 32).** `aeiou datagen`, built with the
cargo feature `formats` as the release is, writes every format class (TFRecord, WebDataset,
HDF5, and Parquet), to directories and object stores, faster, and alone has `--resume`,
`--grow`, `--shrink`, and `--settle`. `aeiou-datagen` gets no new features and stays, until it
is retired, the byte and behaviour reference the tests compare the Rust writer with.

**`aeiou-datagen AST --root DIR [--endpoint NAME=DIR]… [--params-file FILE]… [--param k=v]… [--replicas R] [--dedupe D]
[--compress C] [--writers N] [--dataset NAME]… [--ranks R --rank r --coordinator HOST:PORT] [--config FILE]** writes every dataset that has a format class:
names from the pattern, sizes from the dataset seed (`rng.py` is the runner's sampler),
bytes under `aeiou-positional/4` (numpy's `SFC64` in 4 KiB pieces, `payload_block`; each
sample's bytes the unit's at the sample's file offset, the unit `dedupe_unit`;
bit-identical to the Rust writer's, `tests/test_payload.py`), each file checked against the geometry its framing predicts (`framing.py`), then the
manifest `aeiou run` compares (`schema/README.md` §6; its `format` block names the writer
library). Datasets without a class are left to `aeiou datagen`, which in turn refuses the
ones with a class (since 2026-10-12, built with the cargo feature `formats`, it writes TFRecord,
WebDataset, HDF5, and Parquet itself, byte for byte this writer's files, `tests/test_formats.py` and
`tests/test_object.py` comparing them; `runner/REFERENCE.md` §5). For HDF5 it runs
**`aeiou-header --format JSON --rows N…`** (`aeiou/header.py`, `man/aeiou-header.1.md`),
`Hdf5.header` for each row count, the headers back to back on stdout and nothing else there,
refused when the installed h5py and libhdf5 differ from the format entry's `version`; the
release ships it as one PyInstaller file beside `aeiou`. `tests/test_formats.py` reads the files back with pyarrow and h5py and,
when the runner is built, runs the three container abstracts over them under the `sync`
and `io_uring` backends. `--root`, `--endpoint`, `--writers`, `--rank`, `--ranks`, and
`--coordinator` come through the runner's option layers
(`aeiou/options.py` mirrors `runner/aeiou/src/options.rs`, `runner/REFERENCE.md` §14: the
command line, else `AEIOU_<FLAG>`, else the `[datagen]` table of the TOML file
`--config` or `AEIOU_CONFIG` names, else the default), the rest is the command line's alone,
and the block of what was resolved, with each value's source, is printed as `aeiou datagen`
prints it (`tests/test_options.py`; 2026-10-04). The writers (`--writers`, files written at once;
the name since 2026-10-11, `--threads` before) are processes, not threads (2026-10-11,
`DESIGN_REVIEW.md` §3.69): a `forkserver` that imported the libraries once
forks them, each rebuilds its `Job` (and opens its own object store) from what pickles, and
`map` hands them file ids; one writer, or one file, runs in the process itself.

**On several hosts (2026-10-11, `DESIGN_REVIEW.md` §3.69).** `--ranks R --rank r
--coordinator HOST:PORT`, as `aeiou datagen` has them (`runner/REFERENCE.md` §5, §6), and
started the same way (`aeiou-launch … -- aeiou-datagen …`). `aeiou/coord.py` speaks the
runner's coordinator protocol: a frame is a big-endian `u32` length and a JSON body, the
messages serde's externally tagged form of `coord.rs`'s `Msg`, of which a datagen uses
`Hello`, `Welcome`, `Ready`, `Start`, `Done`, `Result`, `Stop`, and `Heartbeat`, with the
runner's windows (120 s to connect, a heartbeat after 5 s idle, a peer silent for 30 s
gone). Rank 0 runs the `Server` on threads and connects to it as every rank does. The
identity is the abstract's hash, `--replicas`, the parameters, `--dedupe`, `--compress`, and
`--dataset`, compared by its canonical hash and, when it differs, field by field. The order
is the runner's: every rank checks its roots are empty and makes them, the gate opens once
every rank is ready, rank *r* writes ids `[r·⌈N/R⌉, (r+1)·⌈N/R⌉)` of every dataset with
its writers, `syncfs`es the file systems it wrote, and sends its counts (`Done`); rank 0
gathers them, writes the manifests with `ranks` and `hosts` (each rank's host, files,
bytes, start, and end) in the provenance, and sends the verdict every rank exits with. A
failure on any host stops every host. On one host the provenance has `ranks: 1` and one
entry in `hosts`, and the manifests are written after every dataset, not after each.
`tests/test_coord.py`: four ranks over six files (one slice empty) write the one host's
tree byte for byte with the same id; a rank with another `--dedupe` fails both before a
byte is written; the server's refusals in process; and a Python rank's `Hello` read and
refused by `aeiou datagen`'s coordinator, naming the difference, so the frames are the
runner's. `tests/test_object.py`: two ranks into one bucket prefix write the objects
of one host, with the same id. A Python rank cannot join a Rust corpus: the identities differ (the runner's
parameter document is not the Python's), and the two tools write different datasets.

**To an object store (2026-10-11, `DESIGN_REVIEW.md` §3.69).** A writer writes into a byte
stream, never a path: `write_file(out, first_id, sizes, payload, geo)` takes a `Sink` (it
counts the bytes and answers `tell`, for `tarfile` and pyarrow) over an open file or an
upload, and returns what `check_file(name, written, sizes, geo, info)` needs beyond the
count (Parquet: the footer's metadata as the writer wrote it, where the check read the file
back before). For a dataset declared `protocol: s3`, `--endpoint NAME=s3://BUCKET[/PREFIX]`
places its root at a prefix as the runner places it (`datagen.placement` mirrors
`endpoint.rs`, its refusals word for word), the store from the runner's `AWS_*` variables
through `obstore` (the `s3` extra; the Python bindings of the runner's `object_store`), and
each file goes out as one `PUT` or a multipart upload in 8 MiB parts, each sent before the
next is filled, as `aeiou datagen` sends them. The check runs before the close, so a file
that fails it, like any exception, aborts its upload and leaves no object; the prefix must
hold no key, and the manifest is one `PUT` at it. Every writer streams, so a thread holds a
piece of its file, never the file (`DESIGN_REVIEW.md` §3.69, revised the same day). TFRecord
and tar append. Parquet writes one row group at a time, twice: the first pass, of zero bytes
in the samples' sizes into a counting `Sink`, measures the natural footer (its bytes do not
depend on the samples' bytes, since no statistics are written) so the second can pad it to
the declared size; pyarrow holds about three copies of a row group while it writes it (one
page per column chunk). HDF5 cannot be written into a stream by libhdf5 (it seeks back over
its metadata), and h5py's Python file-object driver lays the file out otherwise (the default
shape's data at 1400, not 2048), so `Hdf5.header(n)` takes the file's first `data_offset`
bytes from libhdf5: the same dataset of `n` rows created in a sparse scratch file (in
`/dev/shm` where there is one), one row stored, the metadata read back, the file removed,
cached per row count (a dataset has at most two). A contiguous dataset with no filter and
no fill has metadata independent of the rows' bytes, so the header followed by the rows is
byte for byte the file libhdf5 writes with every row (an 18 GiB file costs 260 KiB of
scratch). `tests/test_formats.py` compares both writers with their library handed every row
at once and checks that writing two 256 MiB files raises the peak memory by far less than
either. `tests/test_object.py` (MinIO from `TEST_MINIO_BIN`, skipped without it) writes each
class into a bucket, compares every object with the directory writer's file of the same
name and the manifests' ids, runs the abstracts over the bucket to the dry run's fingerprint
under `--s3 blocking` and `async` when the runner is built with `object`, and checks a
three-part upload, an aborted one, and the placement refusals.

**Usage errors (2026-10-04).** The Python tools report a wrong command line in the
suite's one frame (`aeiou/usage.py`, the mirror of `runner/aeiou/src/usage.rs`;
`runner/REFERENCE.md` §15): the command as typed, the message, the usage line, the pointer to
the help, exit status 2; every argument the command still lacks is listed at once, from any
layer, and a builder script or a missing file given as the abstract says what an abstract is.
`usage.Parser` is argparse in the runner's look, so `--help` reads the same as `aeiou
run --help`. `tests/test_usage.py` covers the frame of every tool and, when the runner is
built, that `aeiou datagen` and `aeiou-datagen` print the same bytes for the same mistake.

## 7. `aeiou-trace`: the metrics of a real trace (2026-10-01)

The trace side of the locality-metrics check (`GRAMMAR_OPTIONS.md` §5.4, `PROJECT_BRIEF.md`
§6 item 14). `aeiou dry-run --metrics-json` gives an abstract's numbers; this gives the same
numbers, by the definitions of `runner/REFERENCE.md` §10 and in the same document
(~~`aeiou_metrics: 1`~~ `aeiou_metrics: 2` since 2026-10-22, reuse and popularity over extents
and, under `--metrics-block`, blocks, `DESIGN_REVIEW.md` §3.79; with `"source": "strace"`, or
`"ebpf"` for an eBPF capture's trace, below), from an `strace` of the application the
abstract models, and compares two such documents. ~~Standard library only (`aeiou/trace.py`);~~
*Since 2026-10-29 (`DESIGN_REVIEW.md` §3.89, stage 1):* `aeiou-trace` is a binary of the runner's
crate (`runner/aeiou/src/bin/aeiou_trace.rs`), and its `metrics` and `export` are Rust: the strace
reader `strace.rs`, the exporter and the trace file's metrics `export.rs`, the object-store log
reader `objectlog.rs`, the metrics core shared with the dry run (`metrics.rs`, `TraceMetrics`).
The Python parser, metrics, exporter, and object-log reader that this section describes were
ported line for line and deleted; their behavior is kept as the golden corpus
`runner/aeiou/tests/strace/` (every trace the Python tests fed them, with what they made of it,
reproduced exactly by `tests/strace_corpus.rs`), and the Python tests drive the binary as its
acceptance tests. ~~`compare` and `digest` stay in `aeiou/trace.py` and `aeiou/digest.py` until
their stages of §3.89 (the digest's document and report Rust since 2026-10-31, stage 2, below), run by the binary as `python3 -m aeiou.trace` (or `$AEIOU_PYTHON`);~~
(the digest Rust since 2026-10-31, stages 2 and 3; `compare` since 2026-11-01, stage 4, both
below); the digest takes a trace's calls from `aeiou-trace export` (`trace.export_of`, which finds the binary
through `$AEIOU_TRACE`, beside `$AEIOU_RUNNER`, on the `PATH`, or in the checkout's build). The
export reads its input twice, the first pass learning what only the end of the trace says, so
its memory is per open and per path, never per call; on a synthetic strace of 211 MB the port
took 2.8 s and 0.15 GB for the metrics (the Python 36 s and 0.61 GB) and 3.2 s and 0.06 GB for
the export (the Python 50 s and 1.46 GB). The reasoning is in `DESIGN_REVIEW.md` §3.42. **The choices below were made while building
and confirmed by the user the same day (decided 2026-10-01).**

*Since 2026-11-03 (`DESIGN_REVIEW.md` §3.96, brief item 54, phase 1):* `aeiou-trace capture
--root DIR -o DIR -- COMMAND` takes the trace: it checks the node (and, with `--ranks`, every
node and across them), runs the line below with `%network` added, and writes `trace.txt`
beside `capture.json`, the record of the capture (**aeiou-trace**(1), capture; the owner's
guide `CAPTURE.md`). The line by hand stays valid. *Since phase 2, the same day:* with an
`--endpoint` it also preloads the capture's library, which records the application's HTTP
request and response heads into `requests.jsonl` (no credential kept), and sends anchor
`HEAD`s; the readers take the capture directory, its `trace.txt` for a directory's `--root`
and its `requests.jsonl` for a bucket's. *Since 2026-12-17 (`IO500_REGISTER.md` G25):* a
`trace.txt` whose `capture.json` is beside it and names it (its file and sha256) takes its
`source` from the record, `metrics`' and `digest`'s, so the eBPF source's trace, in strace's
text, says `"source": "ebpf"`; the digest's notes add `capture`, the source and the checks the
capture waived. A record of another trace says nothing of it.

```
strace -f --seccomp-bpf -ttt -T -y -v -e 'verbose=!execve,execveat' -s 0 -e trace=%file,%desc,%process,sync,msync,madvise,munmap,mremap,mlock,mlock2,io_setup,io_submit,io_getevents,io_pgetevents,io_cancel,io_destroy -o trace.txt <command>
aeiou-trace metrics trace.txt --root /mnt/data [--exclude GLOB]… [--metrics-block BYTES]
            [--instance-root PID]… [--chain-gap-us US] [--cwd DIR] -o trace.metrics.json
aeiou dry-run x.ast.json --replicas 1 --params-file fitted.params.json --metrics-json abstract.metrics.json
aeiou-trace compare trace.metrics.json abstract.metrics.json [--template-b NAME] [--only PREFIX]… [--max-distance X]
aeiou-trace compare trace.metrics.json abstract.metrics.json --judge [--self other-seed.metrics.json]… [--tolerances FILE]
```

What a trace needs: the command started under `strace`, never `strace -p` attached to it
running, which misses the opens made before it attached (2026-11-02: an export gives such a
descriptor an open at its first use, `"synthesized": true`, and every tool reading it warns
that the trace is incomplete, naming the opens, `DESIGN_REVIEW.md` §3.92); `%network` where
descriptors pass over a socket; `-f` (threads and children), `--seccomp-bpf` (a thread stopped
only at the calls traced, not at every call; the same trace, 3.6 times faster on a
microbenchmark, `DESIGN_REVIEW.md` §3.96), `-y` (the path behind every descriptor; not `-yy`, whose socket
addresses no reader uses and cost milliseconds a connection, though its traces read the same,
which is how a call is known to be on the storage under test), `%process` (the `clone`s,
so descriptor tables and process trees are followed; without it a thread that uses a
descriptor it did not open is attached to the table that has that descriptor and path, and
the document notes `threads_without_clone`; since 2026-12-30 (RC7) only within one node of a
capture set, and never a process whose `clone` the trace shows, whose table is what that call
made it). `-ttt -T` are needed only for `--chain-gap-us`.
The AIO calls are named (`io_setup`, `io_submit`, `io_getevents`, `io_pgetevents`,
`io_destroy`): `strace` classes none of them in `%desc`, and a trace without them loses
every libaio read and write with nothing to show for it. A context the trace shows
`io_setup` make and no `io_submit` name is noted (`aio_contexts_without_io_submit`): the
application never used it, or the trace left `io_submit` out (fixed 2026-10-14). `-v`,
because without it `strace` prints only the first 32 elements of an array: the requests of
an `io_submit` past the 32nd, the events of an `io_getevents`, and the iovecs of a `readv`
or `writev` are cut off (`...]`). A cut array is noted, and `arrays_truncated` says to trace
again: `aio_requests_truncated` counts the requests the return value says were submitted
and the trace does not show (not counted: their file, offset, and size are not in the
trace, and the fan-out is short by them), `aio_events_truncated` the results it does not
show (their requests are taken as complete at the end), and `iov_arrays_truncated` the
vector calls whose length is taken as the larger of the shown iovecs' sum and the bytes
the call moved (fixed 2026-10-14). `-e 'verbose=!execve,execveat'` and `-s 0` (2026-11-04, brief item 62,
`DESIGN_REVIEW.md` §3.97): `execve`'s argument list and environment printed as addresses,
and no call's bytes, so no password, token, or key in them reaches the trace; nothing read
uses them. A trace that prints them is noted (`execve_arguments_printed`,
`buffer_contents_printed`, `trace_may_hold_secrets`), and `metrics` and `digest` warn.

- **Which calls count.** (*Since 2026-12-29* `--exclude` holds for every input, an exported
  file and an object log too, by `runner/aeiou/src/exclude.rs`, and `metrics` refuses for them
  another root than the file's and the options of an strace alone, as `digest` does.)
  Calls on paths under `--root`, less `--exclude` (a glob on the
  part below the root). Library loading, `/proc`, pipes, and sockets are not the workload.
- **Calls to ops.** `open`/`openat`/`creat` → `open`; `read`, `pread64`, `readv`, `preadv`
  → `read` and the same for `write`; `fstat`, and `statx`/`newfstatat` on a descriptor →
  `fstat`, on a path → `stat`; `access`, `faccessat`, `faccessat2` → `access` with its mode
  (contract 0.42); `getdents64` → `readdir`, once per listing (the calls that
  continue a listing and the empty one that ends it are the same op, as the abstract's
  `readdir` is one listing); `unlinkat` with `AT_REMOVEDIR` → `rmdir`; `lseek`, `ioctl`,
  `fsync`, `fdatasync`, `truncate` (its own kind since 2026-11-02, counted as `ftruncate`
  before), `ftruncate`, `fallocate`, `mkdir`, `rename`, `fadvise64`, `close`
  by name. A failed call counts as its op, as an op the abstract expects to fail does.
- **Offsets.** `pread`/`pwrite` carry theirs. `read`/`write` use the position of the open
  file description, tracked from `open`, `lseek`, and the bytes each call moved, shared by
  `dup`ed descriptors, by threads, and across `fork`, and kept whatever the file's name
  does while it is open: a rename of it, of a directory above it, or over it, an exchange, an
  unlink (2026-12-29, RC2 review: the name `-y` prints after a rename was taken for a file
  the trace showed no open of, at position 0). A file renamed out of the roots is outside them
  from there on, whether the trace prints its descriptors' paths or not; one opened outside
  and renamed in gets a synthesized open, its calls exported positioned. An `O_APPEND` write goes to the end
  of the file wherever the trace knows the file's size: from an open that truncated or
  exclusively created it, or a `creat`, kept through `ftruncate`, `truncate`, `fallocate`,
  and every write that extends it. The size is the file's, not its name's: it goes with the
  file through a `rename` and a hard link, and stays with the opens that hold it after an
  `unlink`, a new file under the name having its own (2026-12-29, RC2 review: it was kept by
  path, so a rotated log's appends went to the wrong file's end). An `O_APPEND` write to a file whose size the trace cannot know has an unknown
  base (`append_to_unknown_size`, per open; counted from 0). So do the appends of an
  `io_submit` and of `io_uring`, one after another in the order they were submitted, and a
  POSIX AIO request's where the file ended when it was served; the offset such a request names
  is ignored, as the kernel ignores it (2026-12-29, RC2 review: it was taken at its word).
  Where the size is not known the request counts at the offset it names.
- **Order.** The order in which calls returned (the order of the trace's lines). A trace
  has a real order; the dry run has the round-robin of §10. Only reuse distance depends on it.
- **Instance.** The whole trace is one instance; `--instance-root PID` (repeatable) makes
  each named process tree one, and leaves out what is under none. Reuse distance is per
  instance, as on the dry-run side; popularity is over all of them.
- **Sequential context.** A thread. A run is the consecutive ops of one kind by one thread
  on one path, ended by a gap, the thread's `close` of the path, or the thread's exit.
- **Fan-out and depth.** Only where the trace shows a fork: the requests of one
  `io_submit` (on paths under the root) are a fan-out; their sizes and offsets are in the
  call, their results in the `io_getevents` that reaps them (matched by context and
  `aio_data`; a request never seen reaped is taken as complete and noted). Consecutive
  `io_submit`s of a thread are a chain until the thread issues another counted call or
  more than `--chain-gap-us` passes between a round's end and the next submit. **There is
  no default gap**: without the flag no depth is reported, because the think time that
  separates one search from the next is a property of the application. A beam search done
  by a thread pool of `pread`s has no fork in the trace: its fan-out and depth are not
  recoverable, and that row of the comparison says `none`.
- **Not visible to `strace`:** `io_uring` submissions and page faults on a mapping (an eBPF
  capture's trace holds the `io_uring` requests as `aeiou_uring_sqe` and `aeiou_uring_cqe`
  records, read as the calls they do: `runner/REFERENCE.md` §13, since 2026-11-04; and the
  faults on mappings of files as `aeiou_fault` runs, counted apart from the calls in the
  metrics' `faults` and not replayed, the same day). Not counted: `sendfile`, `splice`,
  `copy_file_range`, whose moves of their descriptors' positions are followed (2026-12-30).
- **`compare`.** One row per metric with both values and a distance in [0, 1]: the
  difference of two shares (mix, ops by kind, first touches, bytes in multi-op runs,
  popularity of the top 0.1/1/10 %), the largest difference between two histograms'
  cumulative shares over the buckets of both (request size, run length, reuse distance),
  the total-variation distance of two exact distributions (fan-out, depth).
  `--max-distance X` exits 1 when a row exceeds it; ~~there is no default, since the
  tolerances for accepting an abstract are not set (`PROJECT_BRIEF.md` §6 item 14).~~ it is
  one number for every row; the rule by class is `--judge`, below (2026-10-02).

**Tolerances: `compare --judge` (added 2026-10-02; `DESIGN_REVIEW.md` §3.55;
decided 2026-10-02: the class values and the two thin margins are fine for now).** A is the trace, B the abstract at the fitted parameters. Each row gets a
verdict, and the comparison exits 0 only when at least one row was judged and none is outside.

- **Allowed distance** = the tolerance of the row's class + the row's largest distance
  between B and each `--self` document. A `--self` document is the same abstract, same
  parameters and `--replicas`, at another seed (`aeiou dry-run --seed N --metrics-json`): an
  abstract is not asked to be nearer the trace than it is to itself. Three other seeds is
  what the tests use. The tool checks the abstract's hash, `--replicas`, ~~block, and sample~~ and block of a
  `--self` document; it cannot check the parameters, which the document does not carry.
- **Which rows (2026-10-22, `DESIGN_REVIEW.md` §3.79).** The extent rows when both documents
  have extents; the block rows when both have blocks, which a capture taken before then
  (`aeiou_metrics: 1`) has alone, so its abstract's dry run is taken with `--metrics-block`
  at the capture's size; block sizes that differ are refused where only the blocks are in
  common, and a pair with neither in common is refused.

  | Class (prefix of the row's name) | Tolerance |
  |---|---|
  | `mix`, `ops` (shares of the op mix) | 0.05 |
  | `request size` | 0.05 |
  | `run length` (the two histograms and the share of bytes in multi-op runs) | 0.10 |
  | `reuse` (first touches, and what a block's previous access was) | 0.10 |
  | `reuse distance` | 0.10 |
  | `extent reuse` (first touches, what a byte's previous access was, the share of partial re-reads; 2026-10-22) | 0.10 |
  | `extent reuse distance` (2026-10-22) | 0.10 |
  | `popularity` | 0.05 |
  | `fan-out`, `depth` | 0.10 |

- **Not judged:** a row with nothing on either side; a popularity row whose top fraction
  is fewer than 10 units on either side (the top 10 % of 16 files says nothing); `depth`
  when the trace was read without `--chain-gap-us`, or a side is an exported trace file or an
  object log, which cannot have it (2026-12-29).
- **The tolerance file** (`--tolerances FILE`, `aeiou_tolerances: 1`), kept beside a kit's
  trace document as `<trace>.tolerances.json`: `tolerances` replaces class values;
  `unseen` lists rows the trace cannot show (a prefix of the row's name and the reason;
  not judged); `outside` records rows known to be outside with the reason (judged, still
  outside, the reason printed). An entry that matches no row, or records as outside a
  row that is within, is reported.
- **These are the repository's defaults.** Whoever accepts abstracts for a workload class
  can publish a file with other values.

The verdicts of the committed pairs (`tests/test_trace.py` reads them from the capture
records, `capture.toml`, §8; the reasons are in each pair's tolerance file):

| Pair | Verdict | Outside or unseen |
|---|---|---|
| `file_per_sample` | accepted | |
| `npy_per_sample`, both corpora | accepted | reuse distance 0.36 on 16 files, where the abstract differs from itself by 0.31 |
| `dcp_save` | accepted | |
| `dcp_load`, three traces | accepted | |
| `diskann_search`, with and without the node cache | accepted | depth not judged (no `--chain-gap-us`) |
| `diskann_build` | not accepted, 9 rows | run-length histograms (unmodeled small files and headers), write-after-write (a header puts the stream's writes off block boundaries), two reuse distances (cause not isolated) |
| ~~`lmcache_local_disk`~~ | ~~accepted~~ | ~~fan-out unseen (a thread pool); the reuse distance of the reads was outside until `keep` was drawn once per round of conversations (`DESIGN_REVIEW.md` §3.57; 1 row before, 6 before the ShareGPT replay, §3.56)~~ |
| ~~`lmcache_local_disk`, AgentX replay at 2 GiB of engine KV~~ | ~~not accepted, 4 rows~~ | ~~each with its reason in the capture's tolerance file (`DESIGN_REVIEW.md` §3.63)~~ |
| ~~`lmcache_local_disk`, AgentX replay at 6 GiB~~ | ~~accepted~~ | ~~(§3.64)~~ |
| ~~`lmcache_local_disk`, AgentX replay with LMCache's `use_odirect`~~ | ~~not accepted~~ | ~~the read-after-write distance (the server's admission order)~~ |
| `lmcache_shared_fs`, writer | not accepted, 1 row | the distance from a file's header write to its chunk write (two store threads); run length and fan-out unseen (a thread pool); 2 rows before §3.57, 7 before the replay |
| `lmcache_shared_fs`, reader | accepted | run length and fan-out unseen; 1 row before §3.57, 4 before the replay |
| `safetensors_load`, `faiss_ivf_ondisk` | nothing judged | the application reads through a mapping: every row is unseen. The exact call counts of their tests and `faults.py` are the evidence for these two. |

The four `lmcache_local_disk` rows are struck since that abstract, the slot model, was retired
with its cases (2026-11-14, `DESIGN_REVIEW.md` §3.99, the addendum "The slot model retired"):
their captures are the KV kit's evidence, `workloads/kvcache/lmcache-local-disk/kit/captures/`,
no longer judged; `tests/test_trace.py` holds the tiered abstract's chunk calls to their call
shapes (buffered and `O_DIRECT`), and the kit's tests read their logs.

**Checked against the runner (2026-10-01).** The runner under `strace` is an application
whose abstract is known, so the trace's numbers must be the dry run's wherever order does
not enter. `tests/test_trace.py` runs `file_per_sample`, ~~`lmcache_local_disk`~~ `lmcache_shared_fs` (since
2026-11-14), and `diskann_search` (one GPU, `sync` backend) that way: read and write counts, bytes,
request sizes, run lengths, block and object popularity, and first touches are equal;
reuse distances differ by the order alone (CDF distance 0.07 to 0.20 on these small
configurations). Fan-out and depth are `none` on the trace side, as said above: the
runner's sub-actors are threads.

**Checked against a real application (2026-10-01).** A traced application's kit is its
mechanism's `kit/` under `workloads/`, and each capture's metrics document, tolerance file,
and fitted parameters are under the mechanism's `cases/<case>/captures/` (`traces/<name>/`
held both until 2026-10-10, `DESIGN_REVIEW.md` §3.66). `file_per_sample`'s kit holds the
first row of the capture plan (`ABSTRACTS.md` §11): PyTorch `DataLoader` + `ImageFolder`
on NFS, the script that was traced and the corpus writer, and its capture the fitted
parameter file and the trace's metrics document. The trace corrected the abstract (a second `lseek` per file,
`stat` and `fstat` per directory in the walk); `tests/test_trace.py` now holds the abstract
at the fitted parameters to that document. Findings in `ABSTRACTS.md` §1, reasoning in
`DESIGN_REVIEW.md` §3.43 (decided 2026-10-01). `npy_per_sample`'s kit is row 2,
`np.load(...)["x"]` as upstream DLIO and any NumPy user issues it: that abstract was rewritten from its trace
(`ABSTRACTS.md` §2, `DESIGN_REVIEW.md` §3.44; explicit seeks decided 2026-10-01; reviewed 2026-10-02, §3.53 and §3.54, all choices decided: the script's `glob` is the phase `enumerate`, on by default, and `tests/test_formats.py` checks `framing` against the installed NumPy).
`dcp_save`'s kit is row 3, `torch.distributed.checkpoint.save` on two ranks
(`ABSTRACTS.md` §3, `DESIGN_REVIEW.md` §3.45, decided 2026-10-02).
`dcp_load`'s kit and `safetensors_load`'s kit are row 4: `torch.distributed.checkpoint.load`
on two ranks, whose trace rewrote the restore's item loop, and safetensors `from_pretrained`,
which maps the shards and issues no `read` (`ABSTRACTS.md` §4, `DESIGN_REVIEW.md` §3.47, not
yet confirmed). A third `dcp.load` trace (`name-order`) showed that the reader takes the
items in the sorted order of their names (a flat state dict's; of a nested one the top-level
keys alone are sorted, 2026-12-31) and that an item's cost depends on where the
buffer was left; the restore carries the buffer's start as a chain since (§3.48, decided
2026-10-01), and `dcp_load`'s `kit/params.py` makes the parameter file from a real
checkpoint's `.metadata`.
`faiss_ivf_ondisk`'s kit is row 6: FAISS `IndexIVFPQ` over `OnDiskInvertedLists`, which maps
the lists file and issues no call on it; its `faults.py` measures with `mincore` what the
trace cannot show (`ABSTRACTS.md` §6, `DESIGN_REVIEW.md` §3.49, decided 2026-10-01).
`diskann_build`'s kit and `diskann_search`'s kit are rows 7 and 5: DiskANN through
`diskannpy`, one index built in 13 shards and then searched; `hops.py` reads the beam search
(rounds, batch sizes, sector spread) off the `io_submit` lines (`ABSTRACTS.md` §5 and §7,
`DESIGN_REVIEW.md` §3.50, decided 2026-10-02).
`lmcache_local_disk`'s kit (the mechanism's, its slot-model abstract retired 2026-11-14, its fits
kept as `kit/captures/<case>/fitted.json` and each capture's `fitted.json`) is row 8: vLLM with LMCache's local-disk backend on a GPU. A
synthetic chat load (`chat.py`) fixed the call sequence (`ABSTRACTS.md` §8,
`DESIGN_REVIEW.md` §3.51, decided 2026-10-02); the committed trace is a replay of ShareGPT
(`replay.py`: the dataset's turns and reply lengths, eight conversations open and served
in turn), and `fit.py` writes `fitted.params.json` from the two logs of that run, the
load's and LMCache's, both in the kit (§3.56, decided 2026-10-02). It is a kit
script and not `aeiou-fit`: it reads no `strace`. `agentx.py` is a second fit of the same
abstracts from a public corpus of agentic coding sessions (SemiAnalysis's InferenceX AgentX
traces on HuggingFace: timestamps, think times, and the prompts' KV blocks as hash ids),
writing `fitted.agentx.params.json`, and its `reference` is the corpus's own chunk
accounting (`agentx.reference.json`), which `tests/test_trace.py` checks a dry run against;
`replay_agentx.py` replays the corpus through a server for the trace and `keep` the corpus
cannot give (`DESIGN_REVIEW.md` §3.59, 2026-10-02, ~~not yet run on a GPU~~ run 2026-10-07
and 2026-10-08, §3.63, at 2 GiB and 6 GiB of engine KV, §3.64). A fit of what an engine
holds records the engine it was fitted at (pool, model, CPU tier, slots) as its parameter
file's `provenance`; `agentx.py holds` checks a replay's holds against a simulation of the
engine's prefix cache, and `agentx.py log` writes the reduced server log the kit keeps.
A prompt trace's format is read apart from its structure (2026-12-19, brief items 74 and 96,
`DESIGN_REVIEW.md` §3.100, "Item 74: a session drawn as a tree of the corpus"): `kit/read_agentx.py`
writes the AgentX corpus as the common prompt trace, whose format `kit/prompt_trace.py` states and
checks line by line (a header, then a request a line: session, node, parent, times, tokens, model,
and block ids; null for what a source does not record), and `kit/trees.py fit` reads only that and
writes each session's tree (`kit/trees.fit.json`: 393 trees, 1,697 sub-agents, 59,443 numbers).
Another source needs a reader of its own and nothing else. A trace whose block ids hold
over all its sessions (`blocks: "trace"`, the corpus's `hash_id_scope: "global"`) is refused, since of what the
sessions share the kit keeps at most the prefix that is stated to it (below) and their sub-agents'
common one; written as `"session"` (`"local"`), it is fitted, and anything else they share is planned as each session's own.
The main agents' prefix, the system prompt and the tool definitions that every session's first prompt starts with, is stated:
`--main-prefix BLOCKS`, in whole blocks of 64 tokens, 0 for none, 511 for the AgentX corpus. It decides how much is stored once and how
much once a session, and no trace tells it: a block's id is its session's own, so a prompt that all share looks the same as a document
of one size in each. A command that needs it and is not given it stops (exit 2, nothing written) with the five lengths the main agents' cuts
kept in the most sessions or the most often, their cuts, sessions, and tokens, how to count the true one, and the command to run with `--main-prefix N` added
(since 2027-01-01; ~~the length their cuts keep, when one stands out, else none~~, a rule changed four times). Those commands are
`trees.py fit`, `agentx.py fit`, `holds`, and `sessions`, `replay_agentx.py`, `heldout.py point --trace` and `replay --half` or `--whole`, and
`b200_load.py run --trace`; give them all the same. A fit records its own, which `heldout.py replay --fit` and `check` take when they are
not given one (`check` stops where its fits differ). Only a corpus with no main agent's prompt at all is not asked about. `trees.generate` is the reference
generator: one tree whole, its events drawn. `kit/heldout.py` reads the corpus as the common trace
(`point --trace TRACE [--half even|odd]`, the helpers in lanes of their own) and takes either fit
(`--fit`); `point --match` (2026-12-21) draws each session's arrival and tree as the KV abstract does at
the seed (the runner's key, `aeiou.rng.position_key` and `site_hash`, over the session's index), the
corpus's side taking its session of that place, so a verdict's sides hold the same sessions. ~~The abstracts do not draw from the trees yet~~ `lmcache_local_disk_tiered.py` reads
`kit/trees.fit.json` at build time since 2026-12-19, as flat tables (`trees`, `tree_nodes`, `steps`, `pool`),
one row a node whatever its class, and its exponential from two arithmetic tables.

`agentx.py sessions` writes the session generator's fit (`kit/sessions.fit.json`, brief item 71:
classes of sessions by mean prompt, quantile tables of their requests, step kinds, batches, and
gaps, a class's per-session draws as its values and the main agent's gaps by the band of the
prompt before them since 2026-12-05, item 83 (e)), which `lmcache_local_disk_tiered.py` read at
build time for its defaults from 2026-11-13 until the trees (2026-12-19); `heldout.py` judges a fit held out (brief item 71).
`lmcache_shared_fs`'s kit is the same load on LMCache's `fs://` backend, twice: an engine on
an empty store, then a restarted engine on the filled one, sent the same requests
(`lmcache_local_disk`'s `kit/replay.py --save`, `--replay`). `workloads/kvcache/lmcache-shared-fs/lmcache_shared_fs.py` emits both abstracts,
`lmcache_shared_fs` and `lmcache_shared_fs_reader`; the reader takes the writer's namespace as
`input` and `same_run` (contract 0.4: `w.namespace(..., input=True, same_run=True)`), so a run
without the writer's `--seed`, `--replicas`, and parameters is refused before the gate
(`DESIGN_REVIEW.md` §3.52, decided 2026-10-02).

**Where a dataset or namespace lives is declared in the script** (contract 0.6,
2026-10-09; `s3` was `object` until contract 0.7): `w.dataset(..., protocol="s3")`,
`w.namespace(..., protocol=...)` for one the application
reaches through an S3 store;
leave it out for a file system. Namespaces sharing a root declare one protocol (V17). A run
places each with `--endpoint` (`runner/REFERENCE.md` §4), and `aeiou-datagen` takes the same
flag; the protocol is not part of a dataset id. ~~The runner refuses `object` until its object
engine is built~~ The runner reads an `s3` dataset through its object engine and writes one
with `aeiou datagen` (`runner/REFERENCE.md` §16, 2026-10-09); ~~an `object` namespace waits for
the engine's writes,~~ it writes and reads an `s3` namespace too (the same night), where
V18 refuses `open` with `APPEND`, `RDWR`, or `EXCL`, `truncate`, `ftruncate`, and `fallocate` on its
objects (`namespace(..., protocol="s3")` raises at the op); ~~`aeiou-datagen` writes
container datasets to directories only (`DESIGN_REVIEW.md` §3.65).~~ `aeiou-datagen` writes
container datasets to object stores too, streaming each file into an upload (§6,
`DESIGN_REVIEW.md` §3.69, 2026-10-11).

**The application's APIs are declared in the script** (contract 0.3, 2026-10-01; `api` and
`cache` since contract 0.6, `posix`, `cache`, and `s3` since 0.7, 2026-10-09):
`Workload("safetensors_load", posix="mmap")`. Leave `posix` out for an application that calls
`read` and `write`. `cache="direct"` declares an application that opens every regular file
`O_DIRECT` (refused under `mmap`, as is an open with `DIRECT` there); leave it out when the open flags of the ops say what it
does. `s3="async"` declares an application whose S3 client keeps many requests in flight
per thread; leave it out for one that blocks on each. V19 refuses an API for a protocol the
workload has no names on, and, with both, APIs of different kinds. The runner uses them as
the default backend (`runner/REFERENCE.md` §4).

**`aeiou-trace export`: the trace file of the `trace` node (added 2026-10-02;
`DESIGN_REVIEW.md` §3.58, `runner/REFERENCE.md` §13).** The same `strace`, through the same
resolver (descriptor tables, `clone` and `fork`, `dup`, `cwd`, the paths under the root),
written as the file the runner executes literally: JSON Lines, a header, one op per line in
the order the calls returned (but for a call that made a path others were refused for, which is
written before them, `runner/REFERENCE.md` §13), a lane per traced task, opens by id, paths relative to the one
`--root`.

```
aeiou-trace export trace.txt --root /mnt/data [--exclude GLOB]… [--cwd DIR] -o app.jsonl
aeiou-trace metrics app.jsonl -o app.metrics.json      # an exported file measures too
```

`export` prints the file's sha256, which the abstract's `w.trace("app.jsonl", sha256)`
names; the runner refuses the file when it differs. What differs from `metrics` on the same
strace, each counted in the header's `notes`: a sequential read or write on an open that
more than one lane used is written **positioned** at the offset the trace shows it used
(`shared_positions_resolved`; the lanes' interleaving decided it, and the runner's lanes
are not that interleaving), as is every read and write on an open whose `O_APPEND` write
went to a known end of the file (`append_positions_resolved`, the writes; that offset is
the file's size, not the open's position),
an `mmap` of a file range is one positioned `read` of the range
(`mmap_as_read`; `metrics` does not count a mapping as a call; an eBPF capture's faults in
it are noted, `faults_not_replayed`, brief item 65), and a call the schema has no op for
(`truncate` by path, `sendfile`, an `ioctl` or `fadvise` the schema does not name) is
dropped by name. `metrics` reads an exported file as it reads an strace (the header is
sniffed), with a lane as the context and the file as one instance, and **gives the same
document as the strace it came from** (`tests/test_trace.py`), which is also what `aeiou
dry-run --metrics` gives for an abstract that is that one node. Under `io_submit` the
members are placed at the submission (the runner issues them there) where `metrics` counts
them at the reap, so the reuse-distance histogram of that pair differs within a round.

An open lives in the digest to the last line that names it (2026-12-30: to its first close,
so what a duplicate or another process's copy of its descriptor did after that was in the
metrics and in no template; an exported file is read twice for it).

**`aeiou-trace digest`: the structural summary a fit is made from (added 2026-10-29;
`DESIGN_REVIEW.md` §3.87, `PROJECT_BRIEF.md` item 47).** The same calls `export` writes,
through the same resolver, or an exported trace file, reduced to a document that can leave
the trace's owner (~~`aeiou_digest: 1`~~ `aeiou_digest: 2` since 2026-10-31, below; no raw path unless `--paths`, no data bytes ever;
its `trace` the file's name, not where it was, since 2026-12-29):

```
aeiou-trace digest trace.txt --root /mnt/data [--exclude GLOB]… [--cwd DIR] [--epochs N] [--candidates N] [--paths] [--text]
            [--metrics-block BYTES] [--instance-root PID]… [--chain-gap-us US] [-o trace.digest.json]
aeiou-trace digest app.jsonl                     # an exported file carries its root
```

`templates`: every run of digits in a path a field (`train/{a:05}/sample_{b:09}.npz`; sixteen
or more hex digits with a letter, `{a:x32}`, and *since 2026-12-29* uppercase ones and a UUID
with its dashes, `{a:x36}`; *since 2026-12-30* the eight characters after `tmp` in a name Python's
`tempfile` makes, `tmp{a:s8}.incomplete`, a field of kind `text`: a component that is `tmp`, eight
of `[a-z0-9_]`, and nothing or a suffix from a `.`, once the trace shows a second name that differs
from the first there in more than its numbers, so one `tmpdownload/` stays as written; and (RC7) the six after `.tmp` in a name Rust's `tempfile`
makes, `.tmp{a:s6}`, safetensors' own while it writes, a whole component of `.tmp` and six letters
or digits, confirmed the same way, though not by two names of letters alone, none a capital but the
first, which may be words (`.tmpfolder`, `.tmpImages`); and (RC7) a directory named for the first digits of the hash
below it, `{a:x2}/{b:x64}.kv`, or two such levels, `{a:x2}/{b:x2}/{c:x64}`: a name of two to four hex
digits of one case, with a hash later in the path that begins with them (`3f/3f9a…`), or, as git's
objects, two digits and the other 38 right below (`3f/9a…`). Every path of the
trace is read for these before the first call is (`FansSeen`): two directories must show it, one of
them with a letter in its name, and at least one path in nine of those there with a hash, since a hash in 256 begins with the letters of
the `be/` or `ad/` it happens to be in; every name of that length there is then the field, with or
without a hash below it. Not told, and a template for each shape of name as before: directories of
one digit, those named for a hash's last digits (nginx's cache), the rest of a hash in any other
split (`3f/9a/…`), and hash directories below others' (`3f/3f9a…/7c/7cd1…`), told at the first, the second a template for each shape of the first's name. `mktemp`'s
`tmp.XXXXXXXXXX` and `mkstemp`'s suffix are of any letters and cannot be told from a word, and
stay a template a name), with each field's value count and range, the
op mix, bytes, request sizes, and per open how it moved through its file (`whole`,
`sequential`, `positioned`, `none`), and, since 2026-11-02 and only where something happened,
its `space` (`DESIGN_REVIEW.md` §3.92): `truncating_opens` (opens with `TRUNC`) and of them
`truncating_opens_of_written` (a path an earlier open had written: data discarded) and
`truncating_opens_of_unseen` (a path the trace had not seen: what it held is not known),
`truncate`, `ftruncate`, `to_zero`, `fallocate` by mode (`KEEP_SIZE|PUNCH_HOLE`, `allocate` for
mode 0), `freed_ranges_bytes`, and `truncated_bytes`, what truncates discarded from files whose
size the trace shows (set by a truncate, moved by every write and allocation after it, carried
through a `rename`, a directory's to every file under it, S-26), beside `truncates_of_unknown_size`, never guessed, so the filesystem's deferred work of taking files apart and
reclaiming their space is in the summary, and an open that truncates (it reads nothing) is told
from one that does not. `lanes`: per traced task its `phases`, runs of units
(the calls on one open, or one path call, or one `io_submit`, or, since 2026-12-29, one open
that failed, which counts in the template's `ops` and never in its `opens` or a site's touches) of one motif on one template,
the motif the op sequence with repeating cycles collapsed (`read+`, `(lseek read)+`), with
repeat counts, bytes, and think time (*since 2026-12-29:* past 1,000 in a lane,
`PHASES_KEPT`, one a template and motif in the order each first came, summed, with
`phases_folded` the phases there were; and a unit is held only until its run is known, not to
the trace's end). `sites`: every template opened at least twice, with
three verdicts, each either decided or `undecided` with `settles`, the evidence that would
decide it: `selection` between `consume` (a permutation pass, each path once per pass) and
`choose` (a draw with replacement), from the passes the path sequence shows (greedy: a pass
ends at the first path it already holds) and, with no repeat, from the birthday bound at 5 %
against `--candidates`, the corpus size (*since 2026-12-29:* two passes or more of equal length are `consume` where a draw with replacement that
touches those paths makes such passes less than 5 % of the time, and `undecided`, saying how
many would do, where it makes them oftener: a draw over two to four files did up to a third
of the time, since 2026-12-30, RC5; passes that overlap, as prefetch
and several workers make them, cut the greedy ones short, so where those are unequal the paths'
touches decide: every path touched equally often, or once less where the last pass is cut
short, is `consume` with its `overlap` when a draw with replacement touches its paths that evenly
less than 5 % of the time, and `undecided` when it may, or when the touches are too even for a
draw and still show no pass; and, since 2026-12-31, RC9, passes each over a part of the set, as
epochs stopped early are (`p_passes_as_long`, `epochs_of_one_length`): `undecided`, the draw
refuted where one from the corpus its distinct paths imply would make so few passes less than
once in 1,000, and not where it may, up to 5 % of the time or where passes of some one length (`LEAST_EPOCH`, 16, or more) would
hold no path twice; anything else is `choose`, but, since 2027-01-01, RC10, for files whose opens read different parts of them or mapped them (`parts_read`, `selection_by_parts`): a loader that opens a shard for each record touches it again for another record, so the draw stands only where the parts, each a path and where its data began, a lane's opens of one file in a row taken as one, are a draw too, also without each file's first and last part, a head or an index read again (`Parts::judged`), and are no blocks that stdio may have read several records in; nor is it a draw where most were touched equally often and the rest fewer (`alike_but_a_few`, a row group read whole for each record of it); over one file whose opens read different parts or mapped it, the parts alone judge, and never decide `choose`, a part that comes again being read for each record it holds or its record drawn again, which one file's few parts do not tell apart, and a file each lane comes to once, by one open or by a second made while the first is held (safetensors), is judged by its passes as a file read whole is (`come_to_once`); and such files have a least number of passes only where their parts are `consume`; the least number of passes, where they are not all of one length, is no more than the times the least-read file was read, since a job that validates several times an epoch reads some files more often than it makes passes); `order` within a pass, `sequential`, `permuted`, or
`other` (*since 2026-12-30, RC5:* `permuted` where a shuffle makes as few or as many ascents,
as few or as many turns, and as common a step 5 % of the time or more, or past 40 pairs;
`other` where it makes them less than once in 10,000, also by the steps no earlier pass had
taken from the same file to the same alone (`first_steps`, since 2027-01-01, RC13: an order shuffled once and kept was
new evidence at each pass), undecided where only the repeats say so, and undecided between, so scans in turn
and an order from both ends, half of whose pairs ascend, are no shuffle; *since 2026-12-17, `IO500_REGISTER.md` G24:* each lane's, over its own passes and the
paths' natural order, or, since 2027-01-01 (RC12, `order_by_name`), that of their names as text where only that is a scan (`sorted`: `text`, which `compare` does not hold against the numbers' order), with its `step` (and, since 2026-12-31, RC9, its `skip` where lanes split a scan by the batch: nine steps in ten of one or of that, or, RC13, of any two, the ranks' step and the skip of their workers, five skips or more, and none back, as shuffled blocks of neighbours have, but those `begun_again` counts, to begin the scan again or for one file out of its turn (RC13: a lane's climb to the end and then from another first file is the scan begun again only where some lane had read a file of it before, which in rounds over folders none had): with another step back a scan is not `sequential`, undecided where nine in ten are still of one step), the merged order shown beside it, and the set's
`shares` among its lanes); `size` per open, `constant`, `per-path` (a
repeated path's bytes the same each time, where sizes drawn per open from those seen would
agree so less than 5 % of the time, since 2026-12-30, RC5; else undecided, as it is, since 2026-12-31, RC9, where an open mapped its file, its offsets then `mapped` and the template's ranges counted under `mapped`), or `drawn`. `open`: every undecided verdict
as a question in the application's terms, its candidates, what settles it, and the
candidates' divergence at `--epochs` passes (the share of the set a draw never reads, e^-N,
against zero for a pass), ranked. **Asking (built 2026-10-29, `DESIGN_REVIEW.md` §3.88):**
`analyze` reads the trace once into an `Analysis` and `document(an, answers=...)` makes the
document from it, so the interview remakes the document without re-reading. `interview(an,
console)` asks, for every site with an open item, the two facts (`FACTS`: files of this kind at
scale, passes the benchmark will run; each a number or Enter), remakes the document with them
(a fact is that site's `--candidates` or `--epochs`, recorded in its `projection`), then asks
each open item in rank order with its candidates labelled (`LABELS`) and "don't know" last;
`fact_check` and the candidate check reject what the trace contradicts, and the interview
re-asks, while a replayed file's rejected answer is listed under `rejected` with `why`
(`evidence` names what decided the verdict). Accepted answers are recorded under `asserted`
with `by` and `at` and beside the verdict as `asserted`, the verdict itself staying the
trace's; an `unknown` stays in `open` marked `answered`. `write_answers` and `read_answers`
are the answers file (`aeiou_answers: 1`), the list `interview` returns, replayed through
`document`. The console is an object with `say` and `ask` (end of input stops the asking), so
the tests script it; the command asks only when stdin is a terminal, no `--answers` file
exists, and `--no-questions` is absent, and it refuses `-` as the trace. `tests/test_digest.py`
holds the verdicts to constructed sequences, the answers to their checks~~, the interview to a
scripted console, and the command to its refusals~~ (the interview and the command in Rust since
§3.89 stage 3, below).

**The site kinds (built 2026-10-29, revised 2026-10-30, §3.88):** `parts_of` turns a
template into its sites, each a `Part` (the template, its kind, its `phase`, its opens; of a
template only read or only written, since 2026-12-30 (RC6), those that moved data, or read or made
an empty file (`moving`), an fsync by another open its file's writer's):
one site of its kind, or, where the template is two phases, two with `phase` `write` and
`read`. A `set` (opened twice or more, read: the verdicts above; read-only names with a hex
field noted that a store written elsewhere fits too, or, since 2026-12-31 (RC8), where the trace
renamed files to those names, `Template::from`, under which names it wrote them); `keyed` (writes and reads
interleaving, a read before a later write or an open both read and written; a hex field
only supports it, `hex_name`: `keyed_of` counts keys, writes, reads after a write and
before any (by when the bytes moved, so an open that reads its key and then writes it read it
before: since 2026-12-30, RC5), re-reads and the top tenth's share, the lag from write to read as histograms
of nanoseconds and of touches; verdicts `lag`, `origin`, `reuse`, `size`); every write
before every read is a `bulk_write` part and a `set` part; every read before the first
write, of paths never written, starting in the trace's first quarter (`parts_of`'s `early`,
from the first call of any lane to the last), a `restore` part, since 2026-12-31 (RC9) of one open too, but a `within` part where that open read under three quarters of its span or came back to an offset more than three times and at a quarter of its reads or more (`half`), the `note` of every `within` part read before the first write saying that a restore fits as well (later, a `set` part), and, since 2027-01-01 (RC12), a job started again in the trace (`resumes_of`: starts told apart by their processes' ends, each that writes reading one save alone, a file or all those a field names, of the last two before it and only before its own first write, no path written once read, no key's hash in the name, and a start of two saves or more among those that loaded and those loaded from), until then `keyed`, its loads a `restore` with `resumed`, the starts that loaded, or a `set` where a start that only reads read several saves, and its writes a `bulk_write` whose paths written again by a later start refute no checkpoint (files and bytes; `size`) and a
`bulk_write` part; `bulk_write` (opened twice or more and only written: `bulk_of` finds
the saves, `saves_of`'s bursts, an open beginning the next once it starts later after the
burst than the burst has lasted, and since 2026-12-31 (RC8) `a_directory_a_save` joining the
bursts of one directory whose files a pause parted, only where each directory is written in one
stretch and each burst's processes, which write in other directories too, wrote in no other burst
of it, judged `simultaneous` when each save's lanes open their
first files within `SIMULTANEOUS` (a quarter) of its length, `one_writer` (one process,
one lane a save; since 2026-12-31, RC8, several processes that each write a save alone are
`staggered`, as they are where two of their writes overlap, unless each had ended before the next
one's first write; a lane is of the process its `clone` or the request library shows,
`Exporter::cloned`, else its own, and an export's header carries both, `processes`), `staggered`, or
`mixed`, with their lanes, spread, length, and interval; every field over the part's paths
(`fields_of`), `varies`, `constant` over two saves or more, else undecided; `rewrite`,
whose paths written again are evidence against a checkpoint (*since 2026-12-17, register G19:*
a byte written again, over a truncate or an unlink, never several opens' disjoint ranges, nor, since 2026-12-31, RC9, the bytes the same open wrote, as zip and HDF5 fill in a header before they close (`Open::own`), but where they come to half its file, each byte counted once (`Open::twice`): `undecided`; nor an `APPEND` open's writes to a file whose size the trace does not show, whatever offset the export gave them; since 2026-12-30, RC4, `replaced` where each save took another
name and was renamed over the one before it, its `replaced_paths` and how often, `replaced`,
which is no such evidence, and its retention `keeps` 1); `sync`; `retention_of` from
the template's successful unlinks and the renames over a file of it the trace wrote or sized
(2026-11-02, `FS_API_SWEEP.md` S-26), and, since 2026-12-30 (RC6), the removals of its files under
the names renames of them or of their directory gave them (`Digester::wrote`), `kept`, `keeps` N, `unsafe` (since 2026-12-31, RC9, a save whose every file a later one wrote over counted no more from then, `held` the rest under `kept`), or, since 2026-12-30 (RC5), undecided
where other files of the deleted file's burst were written between it and its deletion, or, since 2027-01-01 (RC10), where the notes count removals or renames through `io_uring`, which name no path (`by_other_names`), a rename leaving `new_names` undecided too; `label`, `output` with
the refuting evidence (a rewrite, a read after the first write) or undecided with what
`supports` a checkpoint; `size`), or `metadata` (*since 2026-12-17, register G21:* a
template that moves no data, opened twice or more or of two items or more: `metadata_of`, its
items, `life` judged as each lane's order of stages (since 2026-12-31, RC8, those begun at one
time in the lines' order, not by name) with the overlap over all lanes shown as
`phases`, `items_a_lane` shown, `lifetime`, one fact, `items`), or `within` (one open of eight or more reads in
more than one run, and *since 2026-12-17, register G20,* every open of a set that only reads
so, however many, apart from the set's other opens (`reads_apart`), but, since 2027-01-01 (RC11), for the opens
that read their file whole as a loader does, which stay the set's, all or none: `Within::whole`, three quarters or more
of the most any open spans of it, as a restore's few reads back to an offset, and not `strewn` (over the file 20 times or
more and back at two runs in five), in three in four of the files read at many places, where half or more of them are
`onward` (the file gone over `SCAN_TIMES`, 5, times at most, or under a third of the runs going back); over
two files or more, since 2027-01-01 (RC12), judged as a set too (`Part::as_set`): `as_a_set`, the one function a `set` site has
its `epochs`, `selection`, `order`, `shares`, `size`, and projection from, gives it the same beside its own, and its `note`
says so (`asked_both_ways`), since an index of several files and a training set read some columns a file look alike; pooled over its opens: `within_of` gives reuse, span, sequential runs, `skew` against a uniform
spread's top-tenth share, ~~0.1 (1 + 1.75 / sqrt(reads per offset))~~ since 2026-12-30 (RC5)
that of the offsets there are, from the counts a uniform spread gives them, `skewed` where it
gives such a share less than 5 % of the time (and, since 2027-01-01, RC13, that tenth has 1.5 times the even
share of the bytes too: 16 read at one offset before each lookup, SQLite's change counter, are no hot set) and `uniform` where a spread whose hottest tenth
takes half of the reads would look so less than 5 % of the time, and the two verdicts no
trace decides, `memory` and `dependency`). A trace with no times, or whole seconds
(`times_not_told`, from the header's notes `lines_without_timestamps` and, of an strace's own
stamps, `lines_with_whole_seconds`; since 2026-12-31, RC8), is read with each call at its
line's number, so every order, `early`'s quarter included, is the lines', and a bulk write's
`saves` (its `count` null) and a `retention` with deletions are undecided, but for whole seconds
where every burst is told from the next by `WHOLE_MARGIN` (5 s) or more: then only whether the
lanes began together is. `facts_of` names each part's facts
(`candidates` and `passes`; `keys` and `requests`; `values:<field>` per int field not
constant, `passes`, `keep`, and `writers` for one writer; none for a restore; `size`
and `requests`, with `candidates` and `passes` for a `within` part over two files or more, whose `passes` have a least
number only where its files are no draw and three in four of the opens that come back to a file read it from the same places, `come_back_alike`: a search
of every shard at each query makes passes, as many as its queries, and where three in four of its opens go onward through the file and come back to few offsets, as the same queries run twice do not; the places are those of every read of an open, in any order, `places_of`), `fact_check` holds each to the part, `questions_of` a site's questions
(`QUESTIONS_OF`), `verdict_of` the verdict a question is about, `candidates_of` a
question's candidates, `site_name` a site as `0` or `0/write`, and `site_line` the one line
of evidence the interview and the report show per kind. An answer names a `phase` to reach
one site of a split template, else it answers each site of the template that has its fact
or question; and a `kind` (`set`, `within`) where one phase has two sites that do, which the interview writes and an open
item and an `asserted` entry carry only there (`kind_if_two`). Without a kind it is not for a `within` site that has the
question or fact as a set does, where another site has it (`meant`), so an answers file of before RC12 means what it did. A site's `projection` holds its kind's facts, given or None, and which were
asserted. `tests/test_digest.py` holds each kind to constructed traces (`calls_strace`,
whose entries may place an open in time and unlink a path).

*Since 2026-10-31 (`DESIGN_REVIEW.md` §3.89, stage 2):* the digest described above is Rust,
`runner/aeiou/src/digest.rs`, its functions the ones named here (`parts_of`, `bulk_of`,
`saves_of`, `retention_of`, `keyed_of`, `within_of`, `facts_of`, `fact_check`, `open_of`,
`render`), and `aeiou-trace digest` writes its document and report itself. Before the Python
was cut down, every trace its tests fed `analyze` and every document `document` made from it,
with the answers, options, and application given, was recorded with the document, and every
document `render` wrote with its text (`runner/aeiou/tests/digest/`, 140 cases over 74 traces
and 22 reports); `tests/digest_corpus.rs` reproduces each exactly, but for a report's ops of
equal count, listed by name where the Python listed them as they first appeared. It streams:
an open's ops become its unit at its close, a site keeps one record per open, paths are kept
once per template, and the counts per offset of an open are kept only while it is open, ~~or
while it could be a template's one open or one reader, a `within` site~~ and summed at its
close into a few numbers, where it read at eight positions or more (*since 2026-12-17,* G20)
(`tests/trace_tool.rs` holds the peak memory of 960,000 reads to that of 3,200 over the same
opens). The document is version 2:
`metrics`, the `aeiou_metrics: 2` document ~~of the same exported calls (`export::FileMetrics`,
the metrics of an exported file; a line it would refuse, such as an op on an open no line
made, counted in its `notes` as `lines_not_counted`)~~ that `aeiou-trace metrics` writes of
the same input (since 2026-11-02, `DESIGN_REVIEW.md` §3.89, the stage-5 note): of an strace,
the strace's own reading, by a second tracer on a thread of its own fed the lines of the
export's first pass, under the digest's `--instance-root`, `--chain-gap-us`, and
`--metrics-block`; of an exported file or an object log, its exported lines
(`export::FileMetrics`, a line it would refuse counted in its `notes` as `lines_not_counted`),
under `--metrics-block` alone, the other two refused as usage errors, since neither input has
a process tree or the end of an `io_submit` round (`tests/strace_corpus.rs` holds the section
to every metrics document of the golden corpus), and each site's `facts`, `name`, `ask`,
and, where the trace bounds it, `least` and `why`, the value below which `fact_check` rejects
it. On a synthetic strace of 200 MB (npz-shaped opens, four threads, two shuffled passes) the
port takes 7.8 s and 0.21 GB, the metrics included, against the Python's 14.5 s and 1.7 GB over
the same export; the documents are equal. ~~What asks stays Python until stage 3: the binary hands
a digest that would ask (on a terminal, no `--answers` file there, no `--no-questions`) or that
names the application (`--application`, `--applications`) to `python3 -m aeiou.trace`, whose
`interview` and records run as above and get every document from the binary (`digest.Trace`,
which runs `aeiou-trace digest --no-questions` with the answers so far as an answers file, the
trace read again each time; `analyze`, `document`, `report`, `digest_of`), checking a fact
against the site's `facts`; the final document and report are the binary's, given the answers
file the interview wrote. The records' vocabulary (`applications.FACTS`, `QUESTIONS`) is held
to the Rust digest's by `tests/digest_corpus.rs`.~~ (Stage 3, below.)

*Later the same day (§3.89, stage 3):* the interview, the records, and the answers file are
Rust too, `runner/aeiou/src/interview.rs` (`interview`, the `Console` it asks on, `Terminal`,
`fact_check`, `label`, `write_answers`, `read_answers`) and `applications.rs` (below), and the
binary asks itself, the hand-off to Python gone: one analysis, every document the interview
shows remade from it in process, the trace read once. The method was stage 2's: every
interview the Python's tests ran, scripted and on the terminal, was recorded before the Python
was cut, with the lines typed, the records and stated application it was given, and what it
said, asked, answered, and made (`tests/digest/`, 29 `interview-*.json` and the two record
trees they used as `apps-*.json`), and `tests/digest_corpus.rs` reproduces each exactly, red
against a stub first. The command's terminal tests run the binary on a pseudo-terminal
(`tests/trace_tool.rs`). One difference is chosen: on a terminal with an `--answers` path that
does not exist and nothing answered, the Python failed when it handed the empty run back to the
binary ("no such answers file, and no terminal to ask on"); the binary writes the document and
no answers file. `digest.py` keeps only the handle the Python tests of the analysis use
(`Trace`, `analyze`, `document`, `report`, `digest_of`, `write_answers`), until stage 5.

*2026-11-01 (§3.89, stage 4):* `compare` is Rust, `runner/aeiou/src/compare.rs`, and the
binary runs no Python at all (`AEIOU_PYTHON` is gone). It compares observation documents, A
the application's and B the abstract's: a digest (`aeiou_digest: 2`) or a metrics document,
numbers only. **The numbers** are the rows, distances, tolerances, `--self`, and tolerance
file described in this section, ported first: every comparison the Python's tests made was
recorded before the Python was cut (`runner/aeiou/tests/compare/`: 75 row sets, 25
judgements, 25 tolerance files, 63 command lines with the files they named and what they
printed and returned, the capture pairs of `workloads/` among them, and written cases for the
rare refusals) and `tests/compare_corpus.rs` reproduces them, every string exactly. Chosen
differences: a file that is not JSON is refused in serde's words; a bound the parser refuses
(`--max-distance nan`) in the binary parser's; a total-variation distance (fan-out, depth) is
summed over the values in order, where the Python summed over a set in its hash order, so the
two can differ in the last bit (held to 1e-12); a document of neither kind is refused naming
both; and an object log's metrics are described as one (`minio-audit log of BUCKET/PREFIX`),
where the Python described them as a dry run's with every field `None`. **The structure**, when
both are digests, is new (§3.89's design, built as designed): templates paired by
`--pair A=B` (a template in one pair, else refused), then identical text, then shape (fields' kinds and widths, and the kinds of site) where
one template of each side has it; per pair the fields, per site and phase its kind and every
verdict (a side's undecided verdict not compared, its owner's asserted answer compared in its
place and labelled an assertion; where a set stands against a `within` site, the site different and the
verdicts both have compared, since 2027-01-01, RC12), the op kinds, the kinds of its `space` where either side
has one (2026-11-02: truncating opens, of a path written before, `truncate`, `ftruncate`, to
length 0, `fallocate` by mode; never their counts), the motifs, and the peak of lanes at once (the
phases on the template as intervals of their lanes); lanes shown, not judged. B's own I/O is
set aside and listed: names beginning `.aeiou`, and a template of the root that is only stats;
B only, and the root's only where A has no template of it, since an application's root stat is
its own. A template of A with no partner is a
difference, one of B listed; a difference exits 1 and, under `--judge`, makes the verdict `not
accepted` whatever the rows. `--json` prints the comparison as one document (`aeiou_compare:
1`), which the Python tests read rows from. B is the digest of `aeiou dry-run --emit-trace`
(`runner/REFERENCE.md` §13), whose header names the dry run, so its digest's `metrics` are
checked by `--self` as a dry run's metrics document. On the spike of §3.89, `npy_per_sample`
run under `strace` against its emitted digest at the same `--st-blksize`: every verdict and
every row the same but reuse distance (the threads' completion order against the walk's
round-robin), and one `stat` of a sample file, the runner's check before the gate, which shows
on an strace of `aeiou run` as an op kind and a motif. `aeiou/trace.py` keeps `LogHist`,
`binary`, and `export_of` for the tests; its `compare`, `judge`, and CLI were deleted, and its
tests drive the binary.

**Object-store request logs (~~`aeiou/objectlog.py`~~ `runner/aeiou/src/objectlog.rs` since the port
the same day, §3.89; built 2026-10-29, §3.88):** a MinIO audit log
or an Amazon S3 server access log read in place of an strace by `metrics`, `export`, and
`digest`. `source_of(first_line)` tells the format; `export_of(lines, "BUCKET[/PREFIX]", kind)`
turns each request (`Request`, from `minio_request` or `s3_request`) into the calls the runner's
object engine issues for it through the strace `Exporter`, so the header and events are the
exported trace file's, with `source` the log's format: GET open/read/close with the Range's
offset when the log has it, PUT open-create/write/close, HEAD stat, DELETE unlink, listing
open-directory/readdir/close of the prefix, once per listing (a later page, with a
`continuation-token` or `marker`, counted under `list_pages_folded` and exporting nothing, the
engine's readdir listing every page; a prefix not ending in `/` the directory it filters,
`list_prefix_partial`; no delimiter, a listing of every key below the prefix where the engine
lists one level, `list_recursive`; 2026-11-02, `FS_API_SWEEP.md` S-33: each page was a listing
of its own, replayed as about N² requests), multipart open at the start, a write per part at
its time and its place in the object, the sizes of the parts numbered below it whatever order
they came in (the sizes learned in the first pass; a failed part a failed write that moves
nothing, in `metrics` and `digest`; `export` leaves it out, counted under `multipart_parts_refused` and warned of (2027-01-01,
RC12: the replay's store took it, and the next part, or the same one sent again, was then out of order); a part out of order or taken twice noted `multipart_parts_out_of_order`), an upload
with a part the store copied (`CopyObjectPart`, `REST.COPY.PART`) left out of `export` whole, by a first pass made once
more when the log has one, counted under `multipart_copies_left_out` and warned of, and the objects such copies and `CopyObject` made in
the header's `copied` (2027-01-01, RC13: the library's log had each such part as a write of 0 bytes, every log the open and close of an
empty object, which the replay made); an upload is named by its `uploadId` (an id not seen before the oldest upload of the key not yet named),
close at completion; an abort a close noted `multipart_aborted` that removes nothing, S3
keeping the object there, and an upload never completed closed at the log's end on its own
lane, noted (2026-11-02, `FS_API_SWEEP.md` S-29, S-31, S-32: parts were written in log order,
a second upload of a key replaced the first, an abort exported an `unlink`, an upload never
completed was closed at the trace's start; a discard and part numbers for the object engine
wait on brief item 58);
a lane per client host, or per client thread in the capture's log, its requests one after another, those that
overlapped counted under `requests_overlapping` and `requests_in_flight_most` and warned of by `digest` and `export` (2027-01-01, RC13; not
of an access log, its times whole seconds; lanes that model them are not built); requests under the root that went to several hosts, or MinIO deployments, read as one
store's, counted under `stores_or_their_hosts`, named in the header's `stores`, and warned of (2027-01-01, RC13); errors by status (404 `ENOENT`, 403 `EACCES`, else `EIO`) as the
open's or the stat's `ret`, and a failed completion or abort's as the close's, a failed abort
removing nothing; a GET or HEAD answered 304 Not Modified a stat that succeeded, counted under
`not_modified` (2026-11-02, `FS_API_SWEEP.md` S-16: it was an `EIO` open, and a failed
completion a close that succeeded); a capture's own anchors left out and counted under
`anchors_left_out` (2026-12-30, RC7); a GET, PUT, HEAD, or DELETE of a directory's marker, an empty object whose key
ends in `/` (pyarrow puts one a directory, a console one a folder), left out of `export` (`metrics` and `digest` count it as any other), counted under `directory_markers_left_out`, and warned
of by `export`, each prefix it was put at in the header's `marked`, which a run does not take for an input where the trace only
lists it (2027-01-01, RC12: a replay put `run/tab/` as `run/tab`, and MinIO then listed nothing below it), and one of a key that
ends in `/` and that a request of the log so far showed with bytes exported under its name without the `/`, counted under
`keys_end_in_slash`, and warned of; requests outside the root, without an engine call behind them,
without a time, or parts without a start are counted under `notes`, as is `ranges_unknown`
for an access log's partial GET. An access log's key is the one its request line names, by either host style (since
2027-01-01, RC10; its key field is encoded twice for most operations, and was decoded once: `date%3D2026-01-01/`), else its
key field's, decoded twice, or once for `BATCH.` and `S3.` operations (`s3_key`). A MinIO GET is placed by the response's `Content-Range`, else
the request's `Range` from a start; a suffix range, a part GET, or several ranges with neither
place is read from 0 and counted under `ranges_suffix_unknown`, `ranges_part_unknown`, or
`ranges_multiple` (2026-11-02, `FS_API_SWEEP.md` S-30: a suffix range and a part GET were read
from 0 with no note). A MinIO PUT or part is its `X-Amz-Decoded-Content-Length` when it has one
(an aws-chunked `rx` counts the chunks' framing); a duration only in the Go duration
`timeToResponse` is read from it, one in neither field counted under `durations_unknown`; a
replicated request (`X-Minio-Source-Replication-Request`) or one whose `trigger` is not
`incoming` is exported and counted under `requests_replicated` or `requests_internal:<trigger>`;
and a record whose own time is earlier than one before it is counted under
`records_out_of_order`, the largest step back under `records_out_of_order_max_back_us`, the log
read in the order of its lines (2026-11-03, S-35; the man page gives the sort). ~~`trace.metrics_of_events` gives the metrics of events in memory,
`trace.object_log_events` is the commands' hook, and `digest.analyze` detects the log itself.~~
Since the port, the binary tells a log from an strace by its first line, in `metrics` and `export`
alike, and `digest.analyze` takes a log's calls from `aeiou-trace export` as it takes an
strace's. `tests/test_objectlog.py` holds both formats to constructed logs and the commands to
them, through the binary.

**The application records (`applications/`, ~~`aeiou/applications.py`~~ `runner/aeiou/src/applications.rs` since 2026-10-31, §3.89 stage 3; built 2026-10-29, §3.88):**
what the digest knows about the applications whose traces it reads, as data a person extends by
adding a file: one directory per application with `application.toml` (name, display, kind,
summary, path signatures, catalog mechanisms, and, since 2026-12-17, an optional `version_form`,
how a product whose versions are not dotted numbers is answered, said with the question) and `<version>.toml` per version range read
(`from`, `until`, `read`, `sources`, the `[[option]]`s that change the storage workload with the
blind spots a choice causes, unconditional `[[blind_spot]]`s, and `[[assert]]`s in the digest's
own vocabulary of facts and questions, matched to templates by a path glob, each with `source`
and `confidence`); `applications/attributes.toml` is the vocabulary and `load` refuses a record
outside it with every problem listed. `identify` finds the application from the templates (a
signature matches a path or its part after any `/`; the application whose signatures match a
path of the most templates first, ties by name, since 2026-12-17: IO500's run holds mdtest's
names), `resolve` the record for a version (the
one whose range holds it, exact; else the nearest lower, not exact; none below the lowest; the
newest for an unknown version, not exact), `assertions` the record's answers for the templates
the trace has, each carrying the record as its `by` ("Milvus 3.0 record, read 2026-10-29 (high
confidence)"), which `document` keeps in place of the person's, and `blind_spots` what the
chosen options imply. The interview asks the application first, confirming a signature's guess
or listing the records, then the version, then the options, and applies an exact record's
assertions or, for a version no record claims, offers them one by one to confirm; the document
carries `application` and the blind spots as notes, and the answers file carries the
application and the record's assertions with their provenance, so a replay needs no records.
`--application NAME[@VERSION]` states it for the non-interactive path, with the record's defaults.
~~The directory ships in the wheel (`pyproject.toml`, force-include) and `default_dir` finds it
there or in the checkout; `tests/test_applications.py` walks every committed record and holds
the loader to its refusals.~~ Since stage 3 the records are built into the binary (the crate's
`build.rs` embeds every file of the checkout's `applications/`, `shipped`), so the tool carries
them wherever it is copied, and `--applications DIR` reads another tree with the same checks
(`load`); the wheel no longer carries them. `runner/aeiou/tests/applications.rs`, the Python
tests ported, walks every committed record, holds the built-in records to the checkout's, and
holds the loader to its refusals (a TOML error on one line, with its line and column).

## 8. `aeiou-catalog`: the workload catalog (2026-10-10)

`workloads/` holds one directory per I/O mechanism and, under `cases/`, one per case: an AST
and a parameter set, the unit a user asks for and the catalog's row (`DESIGN_REVIEW.md`
§3.66). Building is a compiler's job, a script to an AST; the catalog is data management:
curated records, the vocabulary they are written in, and their consistency with the
abstracts. `aeiou/catalog.py` is that tool, no extra needed (`tomllib` for the records, the schema's `jsonschema` for the ASTs), never writing
an AST or a parameter file.

**The records.** TOML, written by a person:

| File | Holds |
|---|---|
| `<category>/[<class>/]<mechanism>/mechanism.toml` | `category`, `class` (where the category has classes), `application`, `format`, `phase` and `domain` (one value or a list); a `[defaults]` table (`ast`, `replicas`, `length`) while the mechanism has no case, so its row is the abstract at its defaults |
| `cases/<case>/case.toml` | `kind`, `modality`, `model-family`; `replicas` (the replica counts its parameters hold at, ~~`gpus`~~ until contract 0.32; the shape uses the first); `length` (the parameter that only lengthens the run: `requests`, `queries`, `calls`); ~~`metrics_block` (a KV chunk for the KV cases, so every access is one block)~~ (gone 2026-10-22 with blocks, `DESIGN_REVIEW.md` §3.79); one `[[run]]` (`ast`, `params`, one fragment or a list) per AST |
| `captures/<capture>/capture.toml` | `raw_trace` (a pointer, or `"not retained"`); one `[[pair]]` per trace (`trace` stem, `ast`, `params` when the capture's fit differs, `verdict`) |

`test_trace.py` reads its pairs from the capture records (`catalog.capture_pairs`), so a
verdict lives beside the trace it is about; the list kept in the test is gone.

**The dictionary.** `workloads/attributes.toml`: per attribute its meaning, source
(`curated`, `derived`, `measured`), level (`mechanism`, `case`), and values, or for a measured
one its unit, tolerance, and classes (first match, bounds inclusive). A record may state only
curated attributes of its level, with defined values, and the tool refuses the rest: an
unknown key or value, a derived or measured attribute stated by hand, a missing required one
(`required = true`, or `required = { kind = "use" }`: required when the record's `kind` is `use`),
a list where the dictionary does not mark the attribute `multiple`, a category or class
other than the directory's, a directory of the first level that is not a category (or a
category without its directory, or a class directory its category does not define), a run
of an AST the mechanism does not have, a parameter file no run names, a trace no pair judges,
a tolerance file without its trace, two ASTs of one name, a mechanism with neither a case nor
`[defaults]`.

**The tree.** The first level is the dictionary's `category` values and nothing else, the
second level (where a category has one) its `class` values (`DESIGN_REVIEW.md` §3.68). Every
category and class has its directory from the start: `write` makes a missing one and writes
its `README.md` from the dictionary (the meaning, the words it is searched for as, the
classes, the mechanisms there now, or where a first one goes), and `check` holds those READMEs
to what it renders, as it does `CATALOG.md`. `CATALOG.md` opens with the coverage: every
category and class with its mechanism and case counts, empty ones included.

**Derived.** `api` (the AST's `posix` key, `sync` without one), `writes` (a namespace not
`input`), `inputs` (an `input` namespace), `status` (the best verdict of the captures of that
run: accepted, then not accepted, then nothing judged; untraced without one).

**Measured: the shape.** From `aeiou dry-run --metrics-json` of each run, its `total`:

| Attribute | From the metrics |
|---|---|
| `run_length_read`, `_write` | byte-weighted median of `run_length.<kind>.bytes` |
| `request_size_read`, `_write` | byte-weighted median of `request_size.<kind>` (as asked) |
| `read_share` | `bytes_read / (bytes_read + bytes_written)` |
| `metadata` | open, close, stat, fstat, readdir, mkdir, rmdir, unlink, rename, truncate, ftruncate, fallocate per read and write (lseek, ioctl, fsync, fadvise are neither) |
| `reads_own_writes` | 1 when `read_after_write.n` > 0 |
| `reread` | `reuse_extents.read_after_read.n` over the bytes read (first touches and both reuse kinds), in bytes; ~~over the block reads~~ until 2026-10-22 (`DESIGN_REVIEW.md` §3.79) |
| `skew` | `popularity_bytes.top_1_pct`; ~~`popularity_blocks.top_1_pct`~~ until 2026-10-22 |

A byte-weighted median is the bucket at or above which half the bytes lie, so a size is a
quarter-octave bucket's lower bound; a count median is wrong here (the header reads of
`np.load` would make 140 MiB samples 112-byte runs).

The shape is measured **at the case's own parameters** and first GPU count, seeds 1, 2, and
3, the median of the three recorded with its spread and the measures on which the seeds
differ by more than the tolerance (named in the catalog: the case's numbers carry that
error). The user's rule (2026-10-10) was the smallest length at which the numbers are
stable; building it showed that a shorter run is not a cheaper measurement of the same
numbers. Shortening `steps` drops a training job's second epoch (ImageFolder's `reread` 0.00
at 14 of 400 steps, 0.50 at 400); on a fixed index a search's reuse climbs with the run
(DiskANN over SIFT1M re-reads 0.2 % of its block reads at 8 queries, 24 % at 500, 59 % at
2,000, 97 % at 32,000, and its 2 GiB PQ load dominates the read request sizes until about
8,000 queries), and a test of agreement between successive doublings accepts such a slow
trend at the short end, where it barely moves. So the length is the case's, and the rule
serves the cost instead: for a case with a `length`, `write` ~~halves it (down to 1/64) while
the medians stay the case's within their tolerances and records the smallest such length~~
finds the smallest of its halves (down to 1/64) whose medians are the case's within their
tolerances (2026-10-23, below) and records it as
`length.check`, and `check` re-measures there. The full AgentX corpus costs its 98,827
requests three times, once a seed, when its shape is written; CI re-measures it at a fraction
of that, and runs it once more at its full length, the first seed's, for the counts (below).

`shape.json` (`shape.defaults.json` for a defaults row): per run the AST and parameter
file with their SHA-256, the GPU count, ~~the block,~~ the seeds, the length (`param`, `case`,
`check`), `stable` and `moving`, one seed's op count, its counts by kind and bytes read and
written, each dataset's projection as `dry-run --metrics-json` gives it (`datasets`), and per
attribute `value`, `spread`, `class`. `shape_version` 2 since 2026-10-14 (the counts, bytes, and
projections); `check` reports a shape of another version as stale. So is a file that is no
shape, a merge's conflict left in it or a key missing (2026-12-30, RC5: a Python traceback, from
`write` too). And one whose seeds differ, by the tolerances `attributes.toml` has now, on other
measures than its `moving` says, which its recorded medians and spreads tell without a dry run
(2026-12-30, RC5: a changed tolerance left "seeds differ" as it was, `check` passing and `write`
measuring nothing); with the runner, `check` also holds `spread` and `moving` where the check
length is the case's own, whose seeds it runs. Since 2026-12-04 (brief item
83 (i)'s stage 4) a run whose timeline declares a `window` also records `groups`, the first
seed's measured groups as `dry-run --metrics-json` gives them (each one's judged count and its D
as planned, the floor on ideal storage, and on the demand clock), counted exactly as the op
counts are; a run with none records no key, so no other shape changed.

**A load point's case** (2026-12-04, `DESIGN_REVIEW.md` §3.100, "Stage 4's points" (9), P6 (d),
P7 (b) and (c); `catalog._check_load_point`). A case whose abstract declares a window carries the
host's lateness budget, a `[[constraint]]` with `invalid = true` over a measured group's
`late_pPP_s`, in place of the runner's fixed 10 ms. A case may state `alpha`, compute's share of
its SLA's threshold, a number in (0, 1]; it then has one SLA, a constraint `result.group.MEASURE.
pPP_cCC_s <= SECONDS`, and the floor of that measured group in its `shape.json` at that
percentile must be at most alpha × the threshold, so a case whose load does not fit its compute
fails the catalog's check (CI's abstracts job), never a submitter's run. A shape of another
abstract is stale, reported as such, and not read for the floor.

**The descriptions** (2026-10-14, `DESIGN_REVIEW.md` §3.76, `PROJECT_BRIEF.md` §6 item 27).
`aeiou/describe.py` walks an AST at a parameter set and puts it in English: a paragraph (the
AST's `doc`, the records' context, each dataset, each actor's ops in order with the parameters'
values in place and the branches they switch off left out, the shape) and an account (the
parameters with values, defaults, units, and `doc`; the datasets and namespaces; every
statement in order, every op named, every branch marked taken or not; the shape in full).
Expressions over parameters and literals are worked out and shown with their formula, others
stay formulas; distributions are given with percentiles computed from their parameters. `write`
writes each case's `DESCRIPTION.md` (`DESCRIPTION.defaults.md` for a defaults row) and the
paragraphs into `CATALOG.md`; `check` holds them to what it renders. `aeiou-catalog describe AST
[--params-file FILE] [--replicas N]` prints one for any abstract, its shape measured by dry run
unless `--no-shapes`. `test_catalog.py` holds the describer's kinds to the schema's.

**The commands.** `check` validates the records, re-measures every shape at its check
length against the recorded numbers (their tolerances), holds the recorded op count, counts
by kind, bytes, and `datasets` exactly to the first seed's dry run at the case's own length
(the run they came from; one more dry run when the check length is shorter, started first
beside the rest: the descriptions and `CATALOG.md` print these numbers, 2026-10-14), renders
`CATALOG.md`, and fails on any difference; with `--no-shapes` (the builder's tests, no runner) it checks instead that
each shape is there and was measured on the AST, parameter file, GPU count, and length
parameter committed now. Either way each recorded number must be in the class the dictionary's
bounds give it now (2026-12-29: a changed bound left the old class in place, and `check` passed);
`write` puts it there, with no dry run. `write` measures and writes the shapes, the descriptions, and
`CATALOG.md`. CI runs
`check` with the runner in the job that builds it.

*2026-10-23 (the user's request, after a rewrite took 36 minutes on two or three of twenty
cores; goal: the least wait, no CPU wasted):* `write` measures only the shapes that are stale
by that same check (missing, of another `shape_version`, or measured on another AST, parameter
file, GPU count, or length parameter) and keeps the rest as committed, since their numbers
holding is `check`'s to say; `--all-shapes` measures every one, for a change to the runner's
metrics, which no recorded hash shows. *2026-12-04 (brief item 91 (d)):* a shape records the
first seed's plan `fingerprint` and `demand` (`shape_version` 4), which `check` holds exactly as
it holds the op counts, and `write --same-plan` writes nothing unless every shape it measures
keeps both, naming each case whose plan moved: the guard for an edit meant to change nothing
(a script refactored, a helper reworded), which states so and is held to it. *The same day (brief
item 90):* a windowed case's shape records `floor`, each measured group's planned D over
`FLOOR_SEEDS`, seeds 1 to 12, pooled from the dry runs' `aeiou dry-run --instances` (the first
three seeds' runs reused), with its p50, p90, p95, and p99 and each one's 95 % upper bound (the
runner's `bound_rank`); `alpha` judges the SLA's bound of it, under alpha × the SLA's threshold,
in place of the first seed's percentile, and `check` re-measures it. Twelve seeds, since one
seed's p99 rests on a handful of sessions (`DESIGN_REVIEW.md` §3.100, "Scout's variance"). Both commands run their dry runs on one scheduler of
`--jobs N` at once (default the CPUs the process may run on, `sched_getaffinity`: 20 on the
development machine, 4 on CI's runners), from one queue ordered by the op count each case's
shape recorded, the largest first (a case never measured first of all), so the longest case
starts first instead of ending the write alone; every case's first dry runs are queued before
any starts. The check length is searched, not halved in turn: the full length's three seeds and
the first level's run at once; each level is decided on its three seeds against the full run's
medians (never against a neighbouring level, as above), and the next level is queued only once
it is decided: down while a level agrees, up while it differs. The search starts at the check
length the shape recorded before (at half the case's when that was the case's own), and a new
case at the smallest level, since the committed shapes hold at 1/32 (the LMCache AgentX and
chat cases) or only at the full length (every other). A case whose shape changes not at all
thus costs its full length and two levels. Nothing runs speculatively, so no dry run is
wasted; speculating on the level after next would shorten the tail and was left out. The dry
runs are deterministic (positional randomness, no timing) and each search depends on its own
case's numbers alone, so the files are the same at any `N`; memory, not the CPUs, may bound
`N`: a large case's dry run under `--metrics-json` takes gigabytes.

*2026-10-23 (item 40, `DESIGN_REVIEW.md` §3.80):* `write` also writes `workloads/catalog.json`,
the catalog for a program (`render_index`, `INDEX_VERSION` 1), and `check` holds it to the
records as it holds `CATALOG.md`: the vocabulary as a list in the dictionary's order (a measured
attribute's values its classes), and every case a lock names, in the tree's order, with its
curated attributes, GPU counts, lock, description, and per run what it does (the AST's doc),
what it is (its parameter files' docs), and its derived attributes and measured classes. The
runner's `aeiou cases` reads it and never the records (`runner/REFERENCE.md` §18), so the
derivations have this one author.

*Choices made in the build, open to revision:* the shape at the case's own length, re-checked
at a shorter one (above); KV cases measured in chunk-sized blocks (the shares are those at
4 KiB, the work far less); a training job's `steps` is never a `length`; a tolerance may give
both a relative and an absolute bound, either enough (`metadata`: 5 % or 0.005, since a ratio
near zero moves by more than 5 % with no class seeing it); a case with two runs is two rows;
the derived attributes per run; ~~`metrics_block`,~~ `replicas` and the length in `case.toml`
rather than the dictionary, being what the case runs rather than what it is.

## 9. Not yet

- Format classes for Arrow IPC, MDS, and Megatron `.bin`/`.idx`; the Parquet→Arrow conversion
  abstract (`GRAMMAR_OPTIONS.md` §6.5).
- The `strace` → parameter fitting tool (`aeiou-fit`, `ABSTRACTS.md` §11), which will write
  parameter files (`aeiou-trace` of §7 reads the trace and measures; it fits nothing); the offline content verifier (`aeiou-verify`), which `rng.py` and
  `framing.py` now make a short tool.
