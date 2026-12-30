# aeiou-abstract(7)

## NAME

aeiou-abstract - the workload abstract: its model, its JSON form, its parameter files, and the manifests a run compares

## DESCRIPTION

An **abstract** is a workload written as a program over POSIX-shaped I/O operations: the
operation sequence a real application issues, as its author understands it, with the
quantities the application draws at random expressed as distributions. It is authored as a
Python script with **aeiou-build**(1), compiled to one JSON document (`<name>.ast.json`,
the version of the contract it needs in its key `ast`), and executed by **aeiou**(1). The document is the only thing the
runner executes and the only artifact an author publishes with a hash.

The model has three parts:

- **Datasets** exist before the run: files or objects named by a pattern, with sizes drawn
  from a dataset seed, each holding one item, part of one, several, or fixed-size slots (the
  *layout*), and found by the application through the positional shuffle or by id (the
  *access*). They are read-only. A dataset stored in a container format (Parquet, HDF5,
  TFRecord, tar) declares its format class and a *framing*, a generic formula from which the
  runner computes every offset without reading the container's own metadata.
- **Namespaces** are the objects a run creates, named by a pattern over declared fields, with
  sizes computed from the writes that create them, never observed. A namespace declared
  `input` holds the objects a previous run wrote (a checkpoint restore reads what the write
  left), and comes with that run's manifest.
- **Actors** are the concurrent programs: a template with a count (the reserved parameter
  `replicas` by default) whose instances have global ids. An actor's body is statements:
  loops, bindings, conditionals, weighted choices, phases, forks into sub-actors
  (`parallel`, and the PyTorch-shaped `loader`), channels, barriers, emulated compute, and
  the I/O operations.

**Determinism.** Randomness is *positional*: a draw at a site (the JSON pointer of its node;
under a document's `sites: "binding"`, contract 0.40, the name of the `let` or `array` whose
value holds it and its place in that value)
inside loops with indices `(i1 ... in)` on actor `a` is a pure function of `(seed, a, site,
i1 ... in)`. There are no draw counters, no shared random state, and no inputs but the seed,
the actor id, the site, the indices, the parameters, and dataset metadata: no clock, no
completion order. Every loop bound, width, and condition is an expression over these, so the
multiset of operations is fixed before the run starts and every instance can be computed
alone. `consume` draws a sample without replacement through a keyed Feistel permutation of
the dataset at position `g + G * (b * B + j)`, which splits an epoch over the instances with
no coordination; `x @ i` reads a binding as it was at an earlier index of its loop, so a
dependency on recent history is a formula, not a stored list.

**Identity.** The abstract's identity is the SHA-256 of its canonical form: the JSON with
keys sorted, no whitespace, ASCII escapes, floats in shortest round-trip form, and the
`provenance` block removed. A result is the abstract's hash, the parameters in effect, and
the dataset ids. The run's **fingerprint** is the sum modulo 2^64 over operations of a hash
of the operation's kind, actor, indices, effective offset, length, flags, and path; issue
order, phases, `expect` lists, and results are not hashed. Two runs with the same
fingerprint executed the same multiset of positioned operations.

**Backend.** One API per protocol, mirroring the runner's options. The optional root key
`posix` names the API the traced application issues the I/O of its `posix` names through
(`sync`, `io_uring`, `posix-aio`, `libaio`, `mmap`); absent means `sync`. The optional
`cache` is `direct` for an application that opens every regular file `O_DIRECT` (not under
`mmap`); absent means `per-open`, the open flags of the operations. The optional `s3` says
how its S3 client uses the store for its `s3` names: `blocking` (absent) or `async`. The
runner uses all three by default; the operation stream and the fingerprint are the same
under every backend. (Contract 0.7; `api` in 0.6, one key `backend` from 0.3.)

## FORM

Every node, expression, distribution, and handle is a JSON object with exactly one key naming
its kind: `{"read": {...}}`, `{"add": [a, b]}`, `{"zipf": {"s": 1.1}}`, `{"ref": "f"}`.
Sizes are byte integers, durations nanosecond integers; floats appear only as
probabilities, exponents, and distribution parameters. Identifiers are
`[a-z_][a-z0-9_]*`. The top-level keys, in the builder's order: `ast` (the contract
version), `name`, `doc`, `posix`, `cache`, `s3`, `sites`, `params`, `datasets`, `namespaces`, `actors`,
`provenance`.

The on-disk form is pretty-printed JSON, two-space indentation, suffix `.ast.json`. JSON
is the only format on the contract; nobody hand-writes an abstract.

## STATEMENTS

A body is an array of statements: control forms, then I/O operations.

| Kind | Semantics |
|---|---|
| `let {name, value}` | Bind a name to a positional value or a handle, visible to later siblings and child bodies, not to sibling bodies. A `let` is the way to use one draw twice. |
| `loop {index, from, to, step, body}` | `for index in [from, to) step step`. The index joins every random key inside. |
| `parallel {index, width, join, body}` | `width` concurrent sub-actors, index `0..width`, joined at the end; with `join: false`, only inside a `timeline`, the parent goes on at once (V30). |
| `channel {name, capacity, ordered}` | A bounded channel in the enclosing actor, shared by its sub-actors; never inside a `parallel` or `loader` body (V26). |
| `put {channel, seq}`, `take {channel}` | Deliver item `seq`, its position on the channel: 0, 1, 2, ... each put once while the channel is declared (one below 0 or put before is an error); blocks until `seq` is below the items taken plus `capacity`, or the lowest seq not yet put plus `capacity` if lower. Wait for the next item (in `seq` order if ordered). A channel has one taker at a time: two sub-actors of one `parallel` taking on it is an error; never in a `loader` body (V26). |
| `loader {name, index, workers, prefetch, batches, ordered, body}` | PyTorch's DataLoader: `workers` sub-actors, worker `w` builds batches `w, w+W, ...`, an ordered channel of `workers x prefetch` slots bounding batches started, exactly `batches` batches. |
| `barrier {scope}` | `global`, `host`, or a named group. |
| `compute {ns, recompute}` | Emulated compute, scaled by the runner's `--time-scale`. In a timeline `ns` is the demand part, moving the demand clock as the planned one, and `recompute` (contract 0.37, optional, a timeline's alone) the time recomputing what storage did not give, which may read what the run found and moves the planned clock alone (V41). |
| `cond {if, then, else}` | A conditional over indices, parameters, bindings, and the actor id. |
| `phase {name, body}` | A statistics label; no effect on execution or the fingerprint. |
| `group {name, body}` | One statement in its parent whatever it holds (contract 0.35): the statements after it keep their draws, and a draw in it is keyed by `name` and its path within it, wherever it stands; what it binds is read after it. |
| `trace {file, sha256}` | A captured trace of a real application, executed literally, one lane per traced task; for calibration, never comparable across systems as a scored workload. The file is **aeiou-trace**(1) `export`'s. |
| `timeline {name, caches, resources, workers, order, keyed, window, body}` | (`window {history, warmup, measured}`, contract 0.37, V41: nanoseconds of the demand clock; the lanes start at −H, an op planned before zero is never issued and a dry run counts it apart, and a measured group counts when its demand-clock start lies in [W, W + M]; **aeiou run** walks the history in memory before its time zero (since contract 0.38's `state`, which **aeiou datagen** makes).) Lanes planned together (contract 0.15): the body's main line and every sub-actor of a `parallel` in it, each with a planned clock that `compute` moves. The lane planned soonest takes the next step, a tie going to the smaller lane key; a lane runs until its next `compute`. **aeiou check** and **aeiou dry-run** walk it; **aeiou run** issues its lanes' ops at their planned times plus each lane's lag (since 2026-11-13). Its `caches` (contract 0.16), each one layer since contract 0.29, `{name, order, capacity, unit: entries|bytes, full: skip|wait|fail, evict, on_evict}` (contract 0.18: the entry no lane holds whose `order` values, over `cached`, are least evicted first; contract 0.19: `evict {every, when, count}` evicts at planned ticks instead of at store, `when` and `count` over the cache's own `used` and `entries`, and `on_evict {lanes, keep, keep_if, body}` runs `body` for each victim, `victim` its key, on eviction lanes, V35; contract 0.34: a `keep {}` in the body keeps the victim in its place, to be taken again, V39), and its `resources` (contract 0.18), each `{name, capacity}`, are walked with its lanes in planned order; a lane that waits resumes at the planned time of the release that lets it on (V33, V34). Its `workers` (contract 0.20), each `{name, lanes, staging}`, take the bodies of its lanes' `submit`s (V36). Its `order` (contract 0.30) is `plan`, the default and not written, or `run`: a lane's clock after an op is the time the op completed in the run, so what its caches hold when a lane asks follows the run; a dry run with no log of a run steps it as `plan`. |
| `hook {name, scope}` | A callout by name (contract 0.41, V47): `sync` (sync(2)) or `drop_caches` (what `aeiou run --drop-caches` does), each name's generic meaning the runner's and a command bindable in its place (`aeiou run --hook NAME=COMMAND`); `scope` `instance` (each instance), `host` (once a host, between two host barriers), or `run` (once, on the host of instance 0, between two global barriers). Issues no op; never in a timeline. |
| `emit {name, value, reduce}` | Reports `value` as `result.emit.NAME`, reduced over every instance and host by `min`, `max`, `sum`, or `hist` (contract 0.41, V46). A value read from `clock` is a duration (its readings net none) or an instant (one), an instant reduced by `min` or `max` and put on rank 0's clock. Never in a timeline; in neither fingerprint. |
| `count {name, n}` | Adds `n`, a non-negative integer that may read what the run found, to the run's counter `name` (contract 0.39, V44; a timeline's alone): summed from time zero and apart in the judged window, reported as `result.count.NAME` and `.judged`; issues nothing and is in neither fingerprint. |
| `demand {values}` | What this lane of a timeline asks at this point, integers by name (contract 0.30, V37). Issues nothing. Each is hashed with its actor and loop indices into the walk's demand fingerprint, which `aeiou dry-run` prints and `aeiou run --expect-demand` checks: under `order: run` the operations follow the run and the demand does not. |
| `publish {timeline, group, values}` | An entry of the enclosing timeline: these values at this lane's planned time, in group `group` (contract 0.17; 0 when absent) (V30). |
| `acquire {resource, n, hold}` | `n` units of a resource of the enclosing timeline, this lane's until its `release`; the lane waits while they are not free, first come first (contract 0.18, V34). |
| `release {hold}` | What this lane holds under `hold`, given back (contract 0.18, V34). |
| `holds {cache, keys, bind}` | The indices of `keys` whose keys a cache of the enclosing timeline holds at this lane's planned instant, every one, ascending, bound to `bind` as an array; nothing changed (contract 0.28, V33). A lookup's leading run is `run` of that array from the range's first index (a `probe` statement until contract 0.29). `keys {index, from, count, key}` (contract 0.23) is a key range: `key`, an integer, computed with `index` at `from` (0 when absent), `from + 1`, and so on, `count` of them; `chunk_key` gives the key of a sequence's chunk. |
| `set {bind, op, of}` | Arrays a `holds` or a `set` bound, two or more, combined: `union`, `intersect`, or `minus` (the first less all the rest), bound to `bind`, ascending (contract 0.28, V33). |
| `touch {cache, keys}` | Those of `keys` a cache holds, touched as one event (contract 0.19, V33; a key range since contract 0.23). |
| `store {cache, keys, size, present, hold, found, taken}` | Those of `keys` a cache lacks, stored as one event; those it holds left (`present: keep`) or touched first (`touch`, contract 0.23, a lookup that stores what it missed, which on a cache that waits when full waits before it changes anything). With `hold` (only with `present: touch`, V34), what it touched and stored is this lane's until its `release`. `found` binds the leading run held before it, `taken` an array of the indices stored (contract 0.19, V33; a key range since contract 0.23). |
| `answered {index, from, count, workers, plan, bind, body}` | The storage's answers for a range of keys (contract 0.34, V39), in a timeline of `order: run`, directly in a `span`'s body: `body` run once a key, each a `submit` with `join` to `workers`; the keys whose every answering op (one declaring `expect`) succeeded are bound to `bind`, ascending, where the span stands. A failed `open` skips the ops on its handle. A dry run with no log of a run takes a key as present when the array `plan` holds it, every key when there is none. |
| `answer {op, match, plan, then, else}` | One op that declares `expect`, and the body its answer chooses (contract 0.34, V39), in a timeline of `order: run`: `then` when the answer is an error `match: {errno: [...]}` names, `else` otherwise. A dry run with no log of a run takes `plan`, a truth, as whether it matches. |
| `submit {workers, join, body}` | `body` run on a worker lane of the timeline's `workers` at this lane's planned time, worker lane (submission ordinal mod `lanes`); its ops those of the body written inline, so the fingerprint does not move (contract 0.20, V36). With `join: true` (contract 0.26), in a `span`: the span and its lane wait for the body, whose reads draw on the staging the span names. |
| ~~`span {name, staging, body}`~~ `group {name, measure, staging, body}` with `measure` (contract 0.36, the floor; `span` retired) | Reported under `measure`, shared by several groups; with `key` and `close` (contract 0.39, V43; in a timeline), the instances of one key on a lane are one, from the first to the end of the one where `close` holds, what stands between them in it, judged by the first's start, and one nothing closes reported as `result.group.MEASURE.open`, not counted; may hold `compute` and `acquire` and nest, and since contract 0.37 a `store` of `present: touch` (a lookup that waits for its cache's room); transparent to scope, what it binds read after it. As a span was: A measured part of a lane: a run reports its D, a request's own storage wait, by `name`; nothing in the plan (contract 0.20, V36). With `staging` (contract 0.21), the timeline's workers whose staging its reads draw on while in flight. Outside a timeline (contract 0.24): the elapsed time of its body each time it is entered, its own ops and a joined `parallel`'s; no `staging`, no `compute`, and no wait on another actor in it. |
| `array {name, count, index, value}` | `count` values computed once, each with `index` bound as a loop index, read with `elem` and `len` (V32). |
| `open {file, flags, mode, expect}` | Flags from the schema's enum (`RDONLY`, `WRONLY`, `RDWR`, `CREAT`, `TRUNC`, `APPEND`, `CLOEXEC`, `DIRECTORY`, ...). |
| `close`, `fstat`, `stat`, `fsync`, `fdatasync`, `unlink` `{file, expect}` | |
| `access {file, mode, expect}` | Contract 0.42 (V50): `access(2)` of the path, `mode` `[F_OK]` or some of `R_OK`, `W_OK`, `X_OK`; changes nothing; a `HEAD` on an object store. |
| `read {file, len, offset, repeat, expect}` | With `offset`: positioned, the file position unchanged. Without: sequential from the current position. `repeat: until_eof` issues reads of `len` until the known size is exhausted, then the terminating short or zero-length read. |
| `write {file, len, offset, repeat, expect}` | As `read`, without `until_eof`. On a file opened with `APPEND` it goes to the end, whatever `offset` it states. The bytes are positional content keyed by the namespace seed, the path, and the offset. |
| `lseek {file, offset, whence}` | `SET`, `CUR`, `END`. |
| `ioctl {file, request, expect}` | `TCGETS`, `FIONREAD`, `BLKGETSIZE64`. |
| `fadvise {file, advice, offset, len, expect}` | `posix_fadvise`: `NORMAL RANDOM SEQUENTIAL WILLNEED DONTNEED NOREUSE`. |
| `truncate {file, len, expect}` | `truncate(2)` of the path, open or not (contract 0.14). |
| `ftruncate {file, len, expect}`, `fallocate {file, offset, len, mode, expect}` | `mode`, `fallocate`'s flags by name (contract 0.14): `KEEP_SIZE PUNCH_HOLE COLLAPSE_RANGE ZERO_RANGE INSERT_RANGE UNSHARE_RANGE WRITE_ZEROES`; absent, mode 0. |
| `mkdir {dir, mode, expect}`, `rmdir {dir, expect}`, `rename {from, to, expect}` | |
| `readdir {dir, repeat: until_end, expect}` | One listing, `getdents64` until exhausted; a second of one `open` gives no entry, unless an `lseek` to 0 (`SET`) comes between. |

`expect` on an operation lists the errno names that count as success (`ENOENT` on a `stat`
that probes for a file); any other failure aborts the run.

## EXPRESSIONS, HANDLES, DISTRIBUTIONS

**Expressions** are scalar integer arithmetic with floor division: literals; `param`,
`index`, `ref`, `at {ref, index}` (the binding as it was at another index of its loop),
`actor: id|count`, `draw dist`; `elem {array, index}`, `len`, `sum` over parameter arrays (`elem` and `len` also over an `array`); `run {array, from}` and `below {array, bound}` of an array a `holds` or a `set` bound (its leading run from `from`; how many of its elements are less than `bound`; contract 0.28);
`published timeline` (or `{timeline, group}`) and `entry {timeline, group, index, key}`, what the timeline's lanes published before this step, within one group (V30; groups since contract 0.17), never in a `submit` body or an `on_evict` body (contract 0.22, V35, V36); `prev {ref, init}`, the value a `let` of a loop's body took in the previous iteration (V31);
a `seq` of blocks (contract 0.16): `fresh n` (new blocks at this position), `shared {id, n}` (a prefix common to every lane and run), `prefix [s, k]`, `cat [a, b]`, `seq_len s`, and `chunk_key {seq, chunk, per}` (the key of a whole chunk, equal for two sequences exactly when they hold the same blocks up to its end);
`clock {}`, the run's clock in nanoseconds from its start, 0 in a dry run, outside a timeline alone and reaching only an `emit` (contract 0.41, V46), `word {}`, in a namespace's `content` alone, the index of the word made (contract 0.41, V48), `field NAME`, there too, the written object's integer field (contract 0.42, V48), `permute {gen, n, seed, at}`, the `at`-th value of generator `gen`'s permutations of `0..n`, `ior_lfsr` (IOR's LFSR, as IOR's `utilities-rand.c` defines it), not a draw (contract 0.42, V49), `name_matches {of, glob}`, whether the name of an object or a file (its path's last component) matches a glob whole, `*`, `?`, `[...]`, `[!...]`, no escapes (contract 0.43, V51), `table {at, from | keys, values?, else?}`, a value looked up by the band (`from`, lower bounds not decreasing) or the key (`keys`, increasing) that holds `at`, a parameter array or a list of integers and parameters, its values any arm a `cond` takes, without them the entry's place (contract 0.43, V52), `now {}`, the lane's planned time in nanoseconds (contract 0.18, V30), and `demand_now {}`, its demand clock, the planned time with every op and wait taking none and a `recompute` none, a function of the demand (contract 0.37, V41), and `cached attr`, an attribute of the entry a cache's `order` is computed for, only there (contract 0.18, V33); `used: CACHE` and `entries: CACHE`, what a cache of the enclosing timeline holds, in its unit and in entries, at the lane's planned instant, and in a cache's `evict` `when` and `count` that cache's own at the tick (contract 0.29, V33; never in a `submit`'s or an `on_evict`'s body), and `victim {}`, the key of the entry an `on_evict` body runs for, only there (contract 0.19, V33, V35);
`size`, `offset`, `unit_index`, `units`, `chunks` of a handle, `count` and `dirs` of a
dataset; `add sub mul div mod ceil_div min max neg`; `eq ne lt le gt ge and or not`; and
`cond {if, then, else}` whose arms may be expressions, distributions, or handles.

**Handles** name what an operation acts on: `ref` (a binding); `file {dataset, id}`; `dir
{dataset, id}`; `inventory dataset` (its inventory); `object {namespace, fields}`; `consume dataset` (the next sample without
replacement); `pick {dataset, dist}` (a sample with replacement, uniform or by a
distribution over ids); `unit {of, index}` and `column {of, index}` of a container; `file
{of, chunk}` (the container file, or chunk object `k`, of a sample handle). Under `stream`
access `consume` and `pick` return file handles: the shuffle runs over shards.

**Distributions**: `const`, `uniform {lo, hi}` (integers in `[lo, hi)`), `uniform64`,
`normal {mean, sd, min, max}`, `lognormal {median, sigma, min, max}`, `empirical {values,
weights}`, `zipf {s}`, `hotset {fraction, weight}`, `mixture [{weight, dist|null}]`.
Continuous draws round to the nearest integer wherever an integer is consumed. The popular
ids of `zipf` and `hotset` are fixed by the dataset seed, not the run seed.

## DATASETS, NAMESPACES, ACTORS

**Datasets**: `{pattern, layout, access, count, size, seed, samples_per_file, chunk, slot,
format, inventory, protocol, doc}` (contract 0.10). `layout` is how a file or object holds the items: `whole`
(one item), `chunked` (part of one: `chunk` bytes each, named by `{k}`), `compound`
(`samples_per_file` variably sized items, framed by `format`), or `array` (`count` fixed
slots of `slot` bytes in one file, a pattern without fields). `count` is items. Patterns use
`{field[:format]}` with the field `id` (and `k` for chunk objects) and the forms `{id:09}`,
`{id div 1300:05}`, `{id mod 16}`, `{conv:016x}`; the divisor may name an integer parameter,
`{id div files_per_directory:05}` (contract 0.10), so a corpus's directory width is a parameter
like its count; a dataset's directories are the distinct
prefixes up to the last `/`, enumerated in id order. `access` is `map` (the shuffle runs
over samples), `stream` (over files), or `indexed` (items looked up by id, never consumed;
always for an `array`); a consumed dataset's directories are `{id div D}` or none. A
`format {class, reader, version, framing}` block declares the container framing: a file is `file_header || units || file_footer`, a unit is
`unit_header || column chunks || unit_footer`, a column chunk is `header || rows`, a row is
`row_header || fixed || its share of the sample || row_footer`, each with its alignment, and
every field an expression over parameters. A consumed dataset may declare `inventory {name,
entry}`: a file list of it, the file `name` directly in its root, `count × entry` bytes,
written by `aeiou datagen` and read through the `inventory` handle in place of a walk of a
large corpus; under `aeiou run --subset` its reads are issued no further than its size at the
run's count.

**Namespaces**: `{pattern, fields, size, seed, input, same_run, state, content, protocol, doc}`. `content {word}` (contract 0.41, V48): every write carries its instance's words, word i (8 bytes, little-endian) `word` at `word` = i from the write's start, and past its last whole word each byte the low byte of its index, in place of the positional payload (IOR's buffer). `size` is an expression or
`as_written`, the size the writes that created the object leave it (the end of the furthest). `input` marks objects a previous
run wrote, read-only here; `same_run` marks a namespace read under names the writing run
drew, so a run without the writer's seed, instance count, and common parameters is refused.
`state` (contract 0.38) marks objects made before the run by **aeiou datagen**, as the ops planned
before time zero (a window's history) leave them, each with its size, content, and ages, and
changed in place by the run; the root's `.aeiou-state.json` names the plan it was made for, and
`.aeiou-state.dirty`, left by a run, until **aeiou datagen** resets it.

**Protocol.** A dataset or namespace may declare `protocol`: `posix` (the default, a file
system) or `s3` (an S3 object store; `object` until contract 0.7), where the traced
application reads or writes it. A run
places each one with `--endpoint` (**aeiou**(1) ENDPOINTS), so one run may mix protocols; the
operation stream, the fingerprint, and the dataset ids do not depend on it. The runner reads
an `s3` dataset or namespace through its object engine (**aeiou**(1) OBJECT STORES),
where an object is written once, in order from 0, by one upload that its `close` completes
(V18).

**Actors**: `{count, body, doc}`; `count` defaults to `--replicas` (the reserved `replicas`; an actor
of a rank per GPU declares `count: {param: gpus}`; `{actor: count}` is the count). Instances have global ids `0..count`.

**Parameters**: `params` maps each name to a default (a scalar, a distribution, or an
array), with `unit`, `doc`, and `cli` (whether `--param` may override it). The run's
scale is reserved (contract 0.32): `replicas`, set by `--replicas`; `tp` and `pp`, a case's
(declared `cli: false`, default 1, or absent and 1); and `gpus`, replicas × tp × pp.

## SEMANTIC RULES

The schema fixes the structure; the validators (`schema/check.py` and `aeiou check`) add
these, and the builder enforces most of them at construction:

- **V1** Every name resolves. **V2** `replicas` and `gpus` are not declared, nor `hosts` and
  `host_ranks` (contract 0.41: `--ranks`, and the instances on host 0, `ceil(replicas / hosts)`),
  and `tp` and `pp`, when declared, are integers of default 1 that no flag sets. **V3** an `at` on a binding of
  the same loop body uses an index provably below the current one (`i - e` with `e >= 1`).
- **V4** Sizes are computed, never observed: `until_eof` on an `as_written` object only
  through the handle its writes used; `fstat` results are never consumed.
- **V5** Finite and timing-free by construction. **V6** `consume` sits inside a loop, and a
  dataset is consumed in one place (a second `consume` of it draws the same samples), under
  loops of counts fixed for the actor (a count that varies with an enclosing loop repeats
  positions).
- **V7** Object fields match the namespace's. **V8** `empirical` weights match its values.
- **V9** The access mode is one the format class supports. **V10** Continuous draws round.
- **V11** A `let` is visible to later siblings and child bodies only.
- **V12** Datasets are read-only: no write, truncate, allocate, unlink, or rename on a
  dataset handle, no write-mode `open`.
- **V13** No path component begins with `.aeiou`; dataset roots are distinct and not nested.
- **V14** Input namespaces are read-only and come with the writer's manifest.
- **V15** `same_run` needs `input`.
- **V16** (`aeiou run`, with the resolved counts) A `trace` that creates files runs in one
  instance only.
- **V17** Namespaces sharing a root declare one `protocol`.
- **V18** An object of a namespace declared `protocol: s3` is written once, in order from
  0: no `open` with `APPEND`, `RDWR`, or `EXCL`, or with `CREAT` or `TRUNC` without
  `WRONLY`, no `truncate`, no `ftruncate`, no `fallocate`; an `open` with `WRONLY` is closed by a later
  `close` of the same handle in the same body, before an `open` of it again or a `let` of
  a name it reads (a close in a nested body may not run, and the close sends the upload). Offsets are
  positional, so a write the upload has not reached fails the run when it comes.
- **V19** `posix` and `cache` are declared only with a `posix` name (a `trace` counts, its
  files being under `--root`), `s3` only with an `s3` name; with both, the APIs are of one
  kind, defaults counted: `async` with `io_uring` or `libaio`, `blocking` with the others.
- **V20** The fields a layout takes and needs, and its pattern's fields. **V21** An `array`
  is `indexed`; `consume` needs `map` or `stream`; a consumed dataset's directories are never
  `mod`.
- **V22** An `inventory` is a consumed dataset's, its name a constant file name in the root
  that the pattern cannot produce there; the `inventory` handle names a dataset that has one.
- **V23** A divisor named in a pattern is a declared parameter whose default is an integer.
- **V24** In a `parallel` or `loader` body, a `read` or `write` without an `offset`, and any
  `lseek`, names a handle that body opened. **V25** A dataset's size is never below 0.
- **V26** No `channel` or `loader` inside a `parallel` or `loader` body: a channel is the
  actor's, shared by its sub-actors, so it is declared before the fork. A channel a
  loader's body puts or takes on is declared at one site, outside every loop or in the body
  the loader is in, the loader declared at one site. No `take` in a `loader` body.
- **V27** A value whose kind the document shows (a literal, a parameter by its value in
  effect, a binding by its value, a draw by what its distribution yields) is of a kind the
  runner reads where it stands: an integer
  or a number (a float, a bool) for a count, bound, size, offset, id, or distribution
  argument; a number for an operand of arithmetic; a bool or an integer for a condition; the
  field's type for a namespace object's field; two numbers, two strings, two bools, two
  handles, or `null` and anything for a comparison; an array for `elem`, `len`, `sum` (of
  numbers).
- **V29** A `fallocate` mode is one the kernel takes: at most one operation besides
  `KEEP_SIZE`, `PUNCH_HOLE` only with `KEEP_SIZE`, no `KEEP_SIZE` with `COLLAPSE_RANGE`,
  `INSERT_RANGE`, or `WRITE_ZEROES`.
- **V30** A `publish`, `published`, or `entry` names the timeline it is in, an `entry`'s key
  one that timeline publishes; no timeline inside a timeline, and no `channel`, `put`, `take`,
  `loader`, `barrier`, or `trace` inside one; `join: false` only inside one; no `@` naming a
  binding whose definition reads `published` or `entry`. An actor walks one timeline, once: none
  in a `loop`, a `parallel`, or a `loader`, and no second one but in a `cond`'s other arm.
- **V31** A `prev` names a `let` bound directly in a loop's body; no `@` naming a binding
  whose definition reads `prev`.
- **V32** An `array` is never inside a loop and never named as a parameter.
- **V37** A `demand` stands on a lane of a timeline, in no `submit`'s or `on_evict`'s body, with
  at least one value, each an integer; no value reads what follows the run (`used`,
  `entries`, `now`, what a `holds`, a `set`, or a store's `found` or `taken` bound, or a
  `let` computed from one), nor, in a timeline of `order: run`, does the test, bound, or width of
  a `cond`, `loop`, or `parallel` around it.
- **V33** A cache is declared once in its timeline, one with an `order` or a `full` other than
  `skip` having a `capacity`; a `holds`, `touch`, or `store` names a cache of its timeline
  and acts on a key range (contract 0.23), a `store` gives `size` exactly when the cache counts bytes, the binding of a `store` is named by no
  `@` and no `prev`, and a `let` that reads `run`, `below`, `used`, or `entries` by no `@`; a `seq` is read where a sequence is, never as a number.
- **V38** One namespace (contract 0.33): every name an expression reads, a `let`'s, the index
  of a `loop`, `parallel`, `loader`, `array`, or key range, an `array`'s name, the `bind` of a
  `holds` or `set`, a store's `found` and `taken`, is bound by one statement in the document,
  across actors; where it may be read is unchanged, later siblings and child bodies.
- **V39** The storage's answers (contract 0.34): an `answered` and an `answer` stand in a
  timeline of `order: run`; an `answered` directly in a `span`'s body,
  naming the timeline's workers, its body holding an answering op and only ops, `plan` an
  array a `holds`, `set`, or `answered` bound; an `answer`'s `op` one op, each error `match`
  names one it expects, `then` and `else` only ops; a `keep` in an `on_evict` body of a
  cache with timed `evict`.
- **V40** Groups (contract 0.35): a `group`'s name is an identifier naming one group in the
  document, and a group is never an `answer`'s `op`; every other rule judges its statements
  where it stands, and an error names the document's path.
- **V51** A `name_matches` (contract 0.43) has a glob that parses, not empty and every class
  closed, and its `of` is an object or a file.
- **V52** A `table` (contract 0.43) has one of `from` and `keys`, in order (a literal list's
  refused by the checkers, a parameter's at the run), its `values` one an entry and of one kind,
  and an `else` exactly where a miss can be (`keys`, or `from` with `values`).
- **V49** A `permute` (contract 0.42) names `ior_lfsr`, its operands integers, `n` at least 1 and
  `at` at least 0 (a literal's refused by the checkers, an expression's at the run).
- **V48** A `content` (contract 0.41) is on no `input`, `state`, or object-store namespace, and
  its `word` reads `word`, the instance, parameters, literals, and (contract 0.42) `field NAME`,
  an integer field of the written object, by arithmetic alone.
- **V47** A `hook` (contract 0.41) names `drop_caches` or `sync` and stands outside a timeline.
- **V46** The run's clock (contract 0.41): `clock` and `emit` stand outside a timeline; a
  clock's value, through `let`s, reaches only an `emit`'s value, added and subtracted alone,
  netting to none (a duration) or one (an instant, reduced by `min` or `max`).
- **V45** Under `sites: "binding"` (contract 0.40), a draw, `pick`, or `fresh` in an actor's
  body stands in a `let`'s or an `array`'s value, whose name is its site; `sites` is `path` or
  `binding`.
- **V44** A `count` (contract 0.39) stands in a timeline, its name an identifier and its `n` an
  integer, never below zero when walked.
- **V43** A measured group's `key` and `close` (contract 0.39) go together, on a measured group
  in a timeline, an integer and a condition, neither reading what follows the run.
- **V42** A state (contract 0.38) is not `input`, not on an object store, and namespaces sharing
  its root agree on `state`.
- **V41** The demand clock and the window (contract 0.37): a `compute`'s `recompute` and a
  `demand_now` stand in a timeline alone, `demand_now` in no `submit`'s or `on_evict`'s body
  and never positional; there a `compute`'s `ns` reads nothing V37 lists, and under a condition,
  bound, or width V37 refuses it is 0; a `window`'s values
  read parameters and literals alone.

## PARAMETER FILES

A parameter file (`<abstract>.<set>.params.json`, schema `schema/params.schema.json`)
fills the shape's slots: `{"params_version": 1, "abstract", "ast_sha256"?, "doc"?,
"params": {name: value}, "provenance"?}`. A value keeps the kind of the default it
replaces. `aeiou run AST --params-file A --params-file B --param k=v` applies the defaults,
then *A*, then *B*, then `--param`. **aeiou-params**(1) writes, checks, and builds them.

## MANIFESTS

**`.aeiou-dataset.json`**, at each dataset root, written atomically by `aeiou datagen`
first and rewritten as the corpus is written (its `state` `writing`, `growing`, or
`shrinking` until `complete`; a run refuses any state but `complete`), or by
**aeiou-datagen**(1) once, last, `complete`. Its normative part, compared by `aeiou run` for
exact equality with what it resolves: `dataset` (the entry with every parameter reference
substituted, in canonical form), `payload` (generator, version, dedupe and compression
ratios, block size, wrapper version), `format` when the dataset has a format class, and
`manifest_version`. Its SHA-256 is the **dataset id**, which `--expect-dataset-id` pins.
Provenance (the abstract's name and hash, every parameter value, host, times, files
written) is recorded, never compared. No relaxation: a larger dataset is not accepted for a
smaller declared count.

**`.aeiou-namespace.json`**, at every namespace root a run wrote: the resolved definition
of each namespace there, the abstract's name and hash, the seed, the parameters with the run's `replicas` and `gpus`,
each rank's host and GPU range, start and finish times, and the bytes written (no list of
the objects since 2026-12-14: their names are the plan's). A run declaring the namespace
`input` requires it, refuses a root that holds the mark below, refuses on a differing definition (and, for `same_run`, on a differing
seed, instance count, or common parameter), reports the write-to-read gap (`--max-gap`), and
warns when this host wrote part of the GPU range it is about to run (`--require-cold` refuses;
`--rank-rotate` avoids it).

While a run is writing or `--clean-namespaces` is emptying it, and after one of these that died,
the root holds `.aeiou-namespace.started` in its place, by which `--clean-namespaces` knows the files for a run's.
It says which command on which host is at work there, and another run on that root is refused while
it is, the flag given or not; a refusal that cannot tell whether that run is alive, being on another
host, gives the one command that gives the mark up.

A run refuses a non-empty output namespace root unless `--clean-namespaces` is given (and
with it one that holds another workload's dataset or state, or that no run has written), and
a namespace root may not lie inside a dataset root.

## FILES

- `schema/abstract-ast.schema.json`

  The JSON Schema of the document (draft 2020-12), structural rules only.
- `schema/check.py`

  The reference validator: schema, semantic rules, canonical hash, operation counts.
  `aeiou check` must reject everything it rejects, and CI diffs their outputs.
- `schema/params.schema.json`

  The schema of a parameter file.
- `workloads/<category>/…/<mechanism>/`

  The committed abstracts, one directory per I/O mechanism: the authoring script, the
  `*.ast.json` generated beside it and never edited by hand, test-sized parameter sets in
  `params/`, and the mechanism's cases in `cases/<case>/` (a parameter set describing one
  workload, and the captures of the traced application under it).

## SEE ALSO

**aeiou**(1), **aeiou-build**(1), **aeiou-params**(1), **aeiou-datagen**(1),
**aeiou-trace**(1).

The documents named here and above by a path are in the repository, <https://github.com/FileSystemGuy/aeiou>, and not
in the release tarball. The reference: `schema/README.md` (the contract: form, vocabulary, rules, positional
semantics, manifests, parameter files, version history); `runner/REFERENCE.md` §2 (the
hash functions, the permutation, the `consume` position, `x @ i`, the fingerprint);
`builder/REFERENCE.md` §1 (the authoring API); `ABSTRACTS.md` (the workloads as written and
the constructs they needed); `GRAMMAR_OPTIONS.md` (the semantic model and why).
