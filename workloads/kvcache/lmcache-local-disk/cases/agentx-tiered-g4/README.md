# `agentx-tiered-g4`: an unsettled case of `lmcache_local_disk_tiered_g4`

A what-if of `agentx-tiered` (brief item 78): the same sessions on the same engine, G1, and G2,
with LMCache's two L2 adapters active together, G3 on a node-local drive and G4 on shared storage,
each a directory under test of its own (namespaces `kv` and `kv4`; `--endpoint kv4=DIR` places
G4's on the shared system, `--root` or `--endpoint kv=DIR` G3's on the node's drive).

As `agentx-tiered`, the model is dense and the engine one GPU (TP 1): no tensor or expert
parallelism, a chunk one file a tier, loaded whole and asynchronously before the request's
prefill, layer-by-layer loading not modelled (`DESIGN_REVIEW.md` §3.100, "Tensor parallel, not
expert parallel", 2026-12-05).

## Characteristics

At seed 1 and one replica ([`shape.json`](shape.json), measured ~~2026-12-21, sessions drawn as whole
corpus trees~~ 2026-12-28, a main agent's waits in two modes, its growth by its request's index, and a
sub-agent's opening from its sibling's, brief item 74; the same sessions as `agentx-tiered`, its load
point and saturated engine): ~~1,606,676~~ 1,790,217 ops, ~~720,228~~ 748,398 `stat` (every lookup
and store stats each tier), ~~246,222~~ 292,734 `open` and as many `close`, ~~135,170~~ 170,404
whole-file reads of 32 MiB from the two tiers together (~~4.1~~ 5.2 TiB; the split between G3 and G4
is not in the shape), ~~111,052~~ 122,330 files written and renamed into place, ~~55,526~~ 61,165 to
each tier (~~3.4~~ 3.7 TiB), ~~36,729~~ 41,286 `unlink`s, one `mkdir`. 0.61 of the bytes read, 5.1 metadata calls a data call, nearly every read a re-read of a file this
run wrote, the reads skewed. G3 (960 GB) is small enough to evict within the run and G4 (7.68 TB)
serves what it dropped; both sizes are this project's, not the WG's.
[`DESCRIPTION.md`](DESCRIPTION.md) is the whole abstract at these parameters, and the case's row
of [`CATALOG.md`](../../../../CATALOG.md) its attributes beside the others'.

## Fidelity

As the mechanism's (`../../README.md`, "Fidelity"), plus:

**Kind.** `unsettled`, at 1 replica: a what-if of `agentx-tiered` (brief item 78), its tier sizes
chosen to exercise both tiers, its load the scratch port's.

**Evidence.** No capture of its own. Two adapters together are what the 2026-11-22 capture
traced (at the lab's sizes, G3 2 GB and G4 6 GB, Qwen2.5-0.5B); a shared G4 between servers is the
2026-11-29 two-server capture's, on one host.

**Matches.** The mechanism's: each new chunk stored to G3 and G4 at once, each on its own workers
(`store`, `store4`); a lookup `stat`ting both tiers; G3 loaded before G4; a G4 store skipped when
its `stat` finds the file (contract 0.34). Its own counts are held to nothing: some ~~58~~ 8.2
`stat`s in a tier for each file written to it (2026-12-04; 58 over the whole plan before the cut
at W + M), where the capture has 7 or 8, and ~~12.8~~ 2.2 chunks read for each file written to
either, where it has 0.86 (other sizes and sessions), follow from rules read from the source (the
lookup's, the load's).

**Reproducibility.** Demand ~~`625f8b5e2e2c5331`~~ ~~`82bf35b206736a5d`~~ ~~`25982de704b94efa`~~ `decd46145c71ad8d` (2026-12-28) at seed 1 and one replica,
the same as `agentx-tiered`'s; plan fingerprint ~~`df6515830331f288` (`DESIGN_REVIEW.md` §3.100,
"Item 87: the group statement")~~ ~~`5448473a5c6b0be4` (2026-12-04, stage 4 of brief item 83 (i))~~
~~`c81610ac628d908c` (2026-12-21, brief item 74's session trees)~~ ~~`77a3dd1a2059d566`~~ `85bd93003e9f9730` (2026-12-29, brief item 101: a load takes one loop index, not two; the ops the same) (2026-12-28, its
two-mode waits, growth by index, and openings); across seeds `stable = false`,
`read_share`, `metadata`, `reread`, and `skew` moving.

**Comparability.** Demand-level, as the mechanism's; a run places G4 with `--endpoint kv4=DIR`,
and the gate after the run judges G4's names against every host's changes.

**Limits.** A `g4_bytes` set below about 20,000 chunks (671 GB here) may count fewer `g4_stores`
than it writes, and leave files no eviction removes (the mechanism's README, "Scaled by"). Each
adapter's workers bound their unfinished bytes by G2 separately, where LMCache has one G2; the tier
sizes are not the WG's; and the mechanism's limits.

Since 2026-12-01 the sample is a node's: item 84's stage 1 (contract 0.31, commit 9a21a39) made
a case a node's copies sharing its G3 rather than one engine, and the chunk reads rose from
934,691 to 3,247,189 at seed 1 and one replica; item 87 (2026-12-02) retired the padding that
shifted the draws, giving 3,278,808 and one demand for every KV case. The counts and
fingerprints are those of "Characteristics" above; those below are earlier samples.

G3 is a 960 GB drive (28,610 chunks) and G4 7.68 TB (228,881 chunks). These two sizes are this
project's, chosen so that both tiers are exercised within the run, not the WG's: at them G3
reaches its watermark and unlinks most of what it took, G4 never reaches its own, and so G4 serves
the chunks G3 dropped. At seed 1 and one GPU: 116,456 files written to each tier, 205,774 chunks read
from G3 and 152,601 from G4, 96,453 files unlinked in G3 and none in G4 (2026-11-23, the chunk-file
calls changed; before, another sample: 88,707, 83,517, 35,080, and 69,133). With the adapters'
stats, the same day and another sample again: 120,589 files written to each tier, 332,164 chunks
read from G3 and 161,455 from G4, 101,298 files unlinked in G3, and 5,740,435 stats in each tier,
48 for every file written where the lab's capture has 7 or 8: most lookups stat one to three keys
and a tenth more than 600, a prompt whose chunks G2 has dropped, G2 here holding 15,680 chunks
against prompts of up to some thousands. That count follows from the lookup's rule as read from
the source (every key past G2's hit, in every adapter) and is not itself held to a capture.

Since 2026-11-23 (later the same day; another sample again) every chunk of the hit that G2 lacks is
loaded, the ones the GPU already holds too, as the multi-process server does (read from its
source, not traced; `DESIGN_REVIEW.md` §3.100, the note "What the multi-process server loads"):
88,707 files written to each tier, 320,958 chunks read from G3 and 734,220 from G4, 69,133 files
unlinked in G3, 2,190,010 stats in each tier, 32.2 TiB read ~~in the hour~~ over the whole plan (see the correction below). That is 5.9 chunks read
for every file written where the lab's capture has 0.86, at other sizes and sessions; the count
is the rule's consequence here and is not held to a capture.

And the load is all or nothing (contract 0.27, the same day, the same source): the server takes a
G2 buffer for every chunk it would load, and when G2 has not the room nothing is loaded, the hit
is G2's own, and the engine computes and stores the rest again. Another sample: 88,866 files
written to each tier, 348,900 chunks read from G3 and 655,228 from G4, 69,278 files unlinked in
G3, 2,096,859 stats in each tier, 30.6 TiB read ~~in the hour~~ over the whole plan, which is not an hour: the sessions arrive over the hour `window_s` and run to their ends, the last at 51.9 hours of planned time at seed 1 (corrected 2026-11-23, found by running it; the first planned hour holds 46,217 of the 1,004,128 reads and 72,052 of the 177,732 writes, about 1.4 TiB read and 2.2 TiB written). At these sizes the rule seldom
applies (the largest load of one request is 2,068 chunks, G2 holding 15,680); G2's room is the
plan's at the request's instant, the bytes of loads in flight during a run not in it.

Since contract 0.28 (2026-11-23, the same day; another sample again, the statements having
changed) the lookup is written from sets: what each of G2, G3, and G4 holds of the chunks past
G2's hit, the hit the leading run of their union, G3 loading the chunks of it G2 lacks and G4
those neither has. The rules are the ones above, now lines of the abstract; the probe form,
given the same number of statements, plans the same ops to the last one (fingerprint
`8edc49c45a97b621` both ways). At seed 1: 89,958 files written to each tier, 984,977 chunks
read from the two, 69,000 files unlinked in G3, 2,161,935 stats in each tier, 30.1 TiB read
over the plan's 51.9 hours.
Since 2026-11-29 the abstract's timeline follows the run (`order: run`, contract 0.30; the
mechanism's README, "The order follows the run, and the demand is stated"): `aeiou run` needs
`--results PREFIX`, its operations follow the storage under test, and what a result is compared
by is the demand (~~`cb36dd3efba6fb76` over 5,434 statements at seed 1~~ since 2026-12-28 the one under
"Reproducibility" above; `aeiou dry-run`'s
`demand` line; `aeiou run --expect-demand`). The plan below, what storage that answers at once
would be asked, is unchanged, its fingerprint `ef9bcaca0667209f`.

Since 2026-11-29 a prompt is built from its own agent's earlier prompts alone (the mechanism's
README, "An agent's own pool"), another sample: at seed 1, 86,238 files written to each tier,
934,691 chunks read from the two, 64,534 files unlinked in G3, 2,163,730 stats in each tier,
28.5 TiB read, fingerprint `ef9bcaca0667209f`.
Since contract 0.29 (2026-11-23, the same day; the same sample, the statement count kept) each
of G1 to G4 is a cache of its own, one layer, and G2's room the expression `used: g2`: the
same ops, fingerprint `8edc49c45a97b621` at seed 1 and `4d31e3cf229c2f0d` at seed 2 before and
after; this lock and its workload id changed with the contract's version.

What LMCache does with two adapters is read from its source (0.5.5, `v1/distributed/
storage_controllers/`) and, since 2026-11-22, seen in a capture of its multi-process server
(`kit/captures/agentx-mp/`, the mechanism's README): every chunk G2 newly takes is stored in each
adapter that lacks it; a lookup past
G2's hit asks both, the hit is the leading run G2 or some adapter holds, and each chunk of it
G2 lacks is loaded, whatever the GPU holds, by the first adapter that holds it (G3 before G4),
which alone is touched for it, all of them when G2 has room and none when it has not; each adapter
evicts by its own rule, so a chunk G3 dropped is still found in G4. Two things are not settled:

- ~~The calls on a chunk file are the in-process connector's, as in `agentx-tiered`, while two L2
  adapters exist only in LMCache's multi-process server, whose `fs` adapter makes other calls (a
  `stat` before every store and every lookup, a temporary file and a `rename`); no capture of it
  exists (brief item 74).~~ Since 2026-11-23 the calls on a chunk file are the multi-process
  server's `fs_native` adapter's, as captured: a temporary file and a `rename` for a store, open,
  read, close for a load, a chunk the adapter holds never rewritten; and the adapter's `stat`
  of every key looked up, in both tiers, and before every store; and its four workers carry
  its lookups and loads as well as its stores, the request's spans waiting for them, `lookup` and then `load`, the loads submitted only once
  every adapter's lookup has answered (contract
  0.26). Not so: its unlinks, on eviction lanes of their own. The adapter's `O_DIRECT` option was not traced, and the
  abstract has no `direct` parameter.
- Each adapter has workers of its own (`store` and `store4`, `store_lanes` each) for its
  lookups, loads, and stores, so a slow tier does not hold the other's writes; each pool's unfinished bytes are bounded
  by G2's size separately, where LMCache has one G2.

Its sample is not `agentx-tiered`'s: an abstract's draws are keyed by where they stand in the
document, and this one has statements the other lacks, so the same seed gives other sessions.

No capture of its own. The planned trace at seed 1 was checked for consistency (no read of a file not yet
written or already unlinked, in planned order); ~~the probe over both tiers is held by the runner's
tests (`evict.rs`)~~ the set functions the lookup is written from are held by the runner's tests (`evict.rs`), which under contract 0.28 also held them equal to the probe over both tiers that 0.29 removed.
