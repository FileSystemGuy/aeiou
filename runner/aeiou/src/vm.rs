//! The VM: evaluates expressions positionally and walks an actor instance's body, emitting
//! ops to a `Sink`. It holds no state that the abstract does not define: loop frames, `let`
//! bindings, open-file positions, and the as-written byte sums of objects this actor created
//! at this position. A `parallel` or `loader` body is walked once per sub-actor index, in
//! index order; that order is not observable through the sink (the fingerprint is a sum).
//!
//! Definitions the runner fixes here (`schema/README.md` §5 leaves them to it):
//! - a draw at site `s` inside frames with indices `i₁ … iₙ` is `Words(position_key(seed,
//!   actor, s, [i₁ … iₙ]))`;
//! - `consume` position: with the enclosing `loader` (else the innermost loop) as the batch
//!   frame, `b` is the row-major ordinal of the frames down to and including it, `j` and `B`
//!   the ordinal and the product of the frames inside it; an epoch is `N div (G·B)` batches
//!   (`drop_last`); the id is `Perm(N, key(seed, dataset, epoch))(g + G·((b mod epoch_len)·B + j))`;
//! - `x @ i` evaluates `x`'s definition with the frame of `x`'s loop set to `i`, sibling
//!   `let`s of the same body re-evaluated at that index and memoized; below the loop's `from`
//!   the enclosing `cond` takes its other arm;
//! - `until_eof` issues reads of `len` from the position until the computed size is exhausted,
//!   then one more; `readdir` is one op;
//! - a `timeline` (contract 0.15) walks its lanes, its body's main line and every sub-actor of a
//!   `parallel` in it, as one stream: the lane planned soonest goes next, a lane runs until its
//!   next `compute` (which moves its planned clock by `ns`), and a tie goes to the smaller lane
//!   key (the main line's is empty, a sub-actor's its parent's, the parent's fork ordinal, and
//!   its index); `published` and `entry` read what the lanes published before the reading step.

use std::cmp::Reverse;
use std::collections::{BTreeMap, BinaryHeap};
// the VM's own maps under a fast unkeyed hash (A4)
use crate::fasthash::HashMap;
use std::sync::{Arc, Mutex};

use anyhow::{anyhow, bail, Context, Result};
use serde::{Deserialize, Serialize};

use crate::ast::Access;
use crate::ast::*;
use crate::eval::*;
use crate::pattern::FieldValue;
use crate::rng::{labeled_key, position_key, Words};
use crate::seq::{self, Seq};
use crate::writers::{Moment, Named, Place as Stands, Reader};

// ---------------------------------------------------------------- ops and sinks

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[repr(u8)]
pub enum OpKind {
    Open = 1,
    Close,
    Read,
    Write,
    Lseek,
    Ioctl,
    Fstat,
    Stat,
    Fsync,
    Fdatasync,
    Unlink,
    Ftruncate,
    Fallocate,
    Mkdir,
    Rmdir,
    Rename,
    Readdir,
    Fadvise,
    /// `truncate(2)`, by path (last: a kind's number is hashed, so the earlier ones keep theirs).
    Truncate,
    /// `access(2)`, by path (contract 0.42, G10; last, as `Truncate` was).
    Access,
}

impl OpKind {
    pub fn name(self) -> &'static str {
        match self {
            OpKind::Open => "open",
            OpKind::Close => "close",
            OpKind::Read => "read",
            OpKind::Write => "write",
            OpKind::Lseek => "lseek",
            OpKind::Ioctl => "ioctl",
            OpKind::Fstat => "fstat",
            OpKind::Stat => "stat",
            OpKind::Fsync => "fsync",
            OpKind::Fdatasync => "fdatasync",
            OpKind::Unlink => "unlink",
            OpKind::Ftruncate => "ftruncate",
            OpKind::Fallocate => "fallocate",
            OpKind::Mkdir => "mkdir",
            OpKind::Rmdir => "rmdir",
            OpKind::Rename => "rename",
            OpKind::Readdir => "readdir",
            OpKind::Fadvise => "fadvise",
            OpKind::Truncate => "truncate",
            OpKind::Access => "access",
        }
    }

    pub const ALL: [OpKind; 20] = [
        OpKind::Open, OpKind::Close, OpKind::Read, OpKind::Write, OpKind::Lseek, OpKind::Ioctl, OpKind::Fstat,
        OpKind::Stat, OpKind::Fsync, OpKind::Fdatasync, OpKind::Unlink, OpKind::Truncate, OpKind::Ftruncate, OpKind::Fallocate,
        OpKind::Mkdir, OpKind::Rmdir, OpKind::Rename, OpKind::Readdir, OpKind::Fadvise, OpKind::Access,
    ];
}

/// One operation as the abstract issues it: POSIX-shaped, backend-independent.
#[derive(Debug, Clone)]
pub struct Op<'c> {
    pub kind: OpKind,
    pub path: &'c str,
    /// `rename`'s destination.
    pub path2: Option<&'c str>,
    /// Effective byte offset (reads, writes, fallocate) or the `lseek` argument.
    pub offset: i64,
    /// Requested length (reads, writes, ftruncate, fallocate).
    pub len: i64,
    /// Bytes the op is expected to transfer: the returned count of a read, `len` of a write
    /// (a `trace` node's write: its traced count, 0 when it failed, which its metrics and the
    /// position it leaves move by; it is still checked as `len` when it runs); for `readdir`,
    /// the entries expected (−1 when not computable); for `lseek`, the position it sets (what
    /// the call returns, which a trace file's `ret` holds, `emit.rs`).
    pub bytes: i64,
    /// Open flags and mode, `lseek` whence, `ioctl` request, `mkdir` mode.
    pub aux: u64,
    /// The op's `expect` list: errno names the op may fail with (empty: none).
    pub expect: &'c [String],
    /// A read or write that names its offset (`pread`/`pwrite`) rather than using the position.
    pub positioned: bool,
    /// The payload key of the target: the namespace seed for an object, the dataset seed for a
    /// dataset file, 0 otherwise. Not hashed; a backend that writes uses it to generate content.
    pub seed: u64,
    /// A read of an inventory under `--subset` (`DESIGN_REVIEW.md` §3.73 item 5): issued with
    /// length `bytes`, never past the size at the run's count, while `len` (hashed) stays what
    /// the application asks. Not hashed.
    pub capped: bool,
    /// A write to a namespace that declares its content (contract 0.41, V48): the instance's
    /// words, at least `len` rounded up to a word, in place of the positional payload. Not hashed.
    pub content: Option<&'c Arc<[u8]>>,
}

impl Op<'_> {
    /// The length a backend issues: `len`, or for a capped read the bytes it is expected to
    /// return (0 for the read that finds the subset's end).
    pub fn issue_len(&self) -> i64 {
        if self.capped { self.bytes } else { self.len }
    }
}

/// Where an op comes from: the actor instance, its position, and the statistics label.
#[derive(Debug, Clone, Copy)]
pub struct OpCtx<'c> {
    pub template: &'c str,
    pub actor: i64,
    pub indices: &'c [i64],
    pub phase: Option<&'c str>,
}

#[derive(Debug, Clone, Copy)]
pub enum Control<'a> {
    Compute { ns: i64 },
    Barrier { scope: &'a str },
    Put { channel: &'a str, seq: i64 },
    Take { channel: &'a str },
    Channel { name: &'a str, capacity: i64, ordered: bool },
    /// A callout (contract 0.41, V47): never in a timeline.
    Hook { name: &'a str, scope: crate::ast::HookScope },
    /// A value reported under `result.emit.NAME` (contract 0.41, V46): never in a timeline.
    Emit { name: &'a str, value: i64, reduce: crate::ast::Reduce, instant: bool },
}

/// A `parallel` or `loader` node: the sub-actors a sink may run concurrently.
#[derive(Debug, Clone, Copy)]
pub enum ForkKind<'a> {
    Parallel { index: &'a str, width: i64 },
    Loader { name: &'a str, index: &'a str, workers: i64, prefetch: i64, batches: i64, ordered: bool },
}

/// Where `drive` delivers what the VM walks. `dry-run` counts; `run` does the I/O. A driver
/// that multiplexes actors (the `io_uring` event loop) consumes `Vm::next` directly instead.
pub trait Sink<'m, 'a>: Sized {
    fn op(&mut self, op: &Op, ctx: &OpCtx) -> Result<()>;
    /// The walk's demand when it has ended (`Vm::demand`): the sum and the statements.
    fn demand(&mut self, _sum: u64, _n: u64) {}
    /// The measured groups' judged instances when the walk has ended (`Vm::take_groups`).
    fn groups(&mut self, _groups: BTreeMap<String, Vec<(i64, i64)>>) {}
    /// What the walk's timelines tallied (`Tally`), once it has ended.
    fn tally(&mut self, _t: Tally) {}
    /// A timeline's walk has reached planned time `plan` (its next op's).
    fn reached(&mut self, _plan: i64) -> Result<()> {
        Ok(())
    }
    /// A timeline's op planned before time zero, in its window's history (contract 0.37): never
    /// issued by a run, so neither in the fingerprint nor in what is counted.
    /// `plan`, its planned time (negative): `aeiou datagen` makes a state's files from these.
    fn history(&mut self, _op: &Op, _plan: i64) -> Result<()> {
        Ok(())
    }
    fn control(&mut self, _c: Control<'a>, _ctx: &OpCtx) -> Result<()> {
        Ok(())
    }
    /// A `span` outside a timeline begins (its name) or ends (contract 0.24): the run times
    /// what is between; the dry run has nothing to time.
    fn span(&mut self, _begin: Option<&'a str>) -> Result<()> {
        Ok(())
    }
    /// A `parallel` or `loader`. Return `Ok(false)` to have the VM walk the sub-actors inline,
    /// in index order (the dry run). A sink that runs them itself takes a `Snapshot` from the
    /// closure, resumes one `Vm` per sub-actor from it, and calls `start_sub` per index and
    /// drives it to the end; a `parallel` is joined before returning, a `loader` at `finish`.
    fn fork(&mut self, _kind: &ForkKind<'a>, _snapshot: &dyn Fn() -> Snapshot<'m, 'a>) -> Result<bool> {
        Ok(false)
    }
    /// A `trace` node: the captured trace to run at this position (`trace.rs`). The dry run
    /// walks it in line order; the run gives it one thread per lane.
    fn trace(&mut self, t: &Arc<crate::trace::TraceFile>, _ctx: &OpCtx) -> Result<()> {
        bail!("trace `{}`: this driver does not run traces", t.name)
    }
    /// The actor instance (or sub-actor) has walked its whole body.
    fn finish(&mut self) -> Result<()> {
        Ok(())
    }
}

/// The per-op hash whose sum over the run is the workload fingerprint. Order-independent by
/// construction (`NAPKIN_MATH.md` §8.D); `phase`, `expect`, and results are not hashed.
/// A `demand`'s hash (contract 0.30): the actor instance, the indices of the loops it stands
/// in, outermost first, and its values by name. A walk's demand fingerprint is their sum.
/// What stands for the actor instance in the keys of a lane of a timeline keyed by its lanes
/// (contract 0.31): instance 0's id on every instance, so one instance's walk draws what an
/// actor-keyed timeline's instance 0 draws, and a single node's plan and demand are those of
/// the single engine before.
pub const LANE_KEYED: i64 = 0;

pub fn demand_hash(actor: i64, indices: &[i64], values: &[(&str, i64)]) -> u64 {
    let mut buf = Vec::with_capacity(64);
    buf.extend_from_slice(&(actor as u64).to_le_bytes());
    buf.extend_from_slice(&(indices.len() as u32).to_le_bytes());
    for i in indices {
        buf.extend_from_slice(&i.to_le_bytes());
    }
    for (k, v) in values {
        buf.extend_from_slice(k.as_bytes());
        buf.push(0);
        buf.extend_from_slice(&v.to_le_bytes());
    }
    xxhash_rust::xxh3::xxh3_64_with_seed(&buf, 0x0f1e_6e12_de3a_0000)
}

pub fn op_hash(op: &Op, ctx: &OpCtx) -> u64 {
    let mut buf = Vec::with_capacity(64 + op.path.len());
    buf.push(op.kind as u8);
    buf.extend_from_slice(&(ctx.actor as u64).to_le_bytes());
    buf.extend_from_slice(&(ctx.indices.len() as u32).to_le_bytes());
    for i in ctx.indices {
        buf.extend_from_slice(&i.to_le_bytes());
    }
    buf.extend_from_slice(&op.offset.to_le_bytes());
    buf.extend_from_slice(&op.len.to_le_bytes());
    buf.extend_from_slice(&op.aux.to_le_bytes());
    buf.extend_from_slice(op.path.as_bytes());
    if let Some(p2) = op.path2 {
        buf.push(0);
        buf.extend_from_slice(p2.as_bytes());
    }
    xxhash_rust::xxh3::xxh3_64_with_seed(&buf, 0x0f1e_6e12_a1e7_0000)
}

pub fn flag_bits(flags: &[OpenFlag]) -> u64 {
    flags.iter().fold(0u64, |acc, f| acc | (1 << (*f as u8)))
}

/// The mode field's mark of an explicit mode 0, which 0 itself cannot carry: 0 is no mode
/// (the runner's 0644). Only this mode is marked, so every other open hashes as it did.
const MODE_ZERO: u64 = 1 << 31;

/// An open's `aux`: its flags' bits, and its mode in the high 32 bits.
pub fn open_aux(flags: &[OpenFlag], mode: Option<u32>) -> u64 {
    let m = match mode {
        Some(0) => MODE_ZERO,
        m => m.unwrap_or(0) as u64,
    };
    flag_bits(flags) | (m << 32)
}

/// The mode an open's `aux` carries: `None` when it names none (`FS_API_SWEEP.md` S-21: an
/// explicit 0 was taken for none and created the file 0644).
pub fn open_mode(aux: u64) -> Option<u32> {
    match aux >> 32 {
        0 => None,
        MODE_ZERO => Some(0),
        m => Some(m as u32),
    }
}

// ---------------------------------------------------------------- the VM

#[derive(Debug, Clone, Copy)]
struct Frame<'a> {
    name: &'a str,
    idx: i64,
    from: i64,
    step: i64,
    iters: i64,
    loader: bool,
    /// A `parallel`'s or a `loader`'s: what is walked under it is a sub-actor's.
    fork: bool,
}

#[derive(Clone)]
struct Binding<'a> {
    value: Value<'a>,
    body: &'a [Node],
    /// The `let` that bound it: of two `let`s of one name in a body, the one in scope.
    def: &'a ExprLike,
    /// Bound by a `lookup` (contract 0.16): the walk's value, which `@` cannot recompute.
    walked: bool,
}

/// Sequences whose chunk keys a walk holds, the latest last.
const KEY_MEMO: usize = 4;

/// An entry of a tier: its size in the tier's unit, what an `order` reads of it, the holds on
/// it, and its place in the victim order while it has none.
struct Ent {
    size: i64,
    stored: i64,
    touched: i64,
    freed: i64,
    hits: i64,
    pos: i64,
    holds: u32,
    ord: Option<Place>,
}

/// An entry's place in its tier's victim order: its `order` values, then the event count it
/// was stored at, then its `pos`, then its key, so entries equal in the order (the chunks of
/// one store under an order without `pos`) are each a victim, least `pos` first (2026-11-22).
type Place = (Vec<i64>, u64, i64, i64);

impl Ent {
    /// The values `cached` reads, in `CachedAttr`'s order.
    fn attrs(&self) -> [i64; 6] {
        [self.stored, self.touched, self.freed, self.hits, self.pos, self.size]
    }
}

/// A tier of a timeline's cache (contract 0.16; its order, holds, and `full` contract 0.18):
/// its entries by key and, of those no lane holds, the victim order (an entry's `order` values
/// and the event count it was stored at, least first). `unheld` is the size of those.
struct Tier<'a> {
    capacity: Option<i64>,
    bytes: bool,
    full: Full,
    order: Option<&'a [Expr]>,
    /// Timed eviction (contract 0.19): victims go at its ticks, never at store.
    timed: bool,
    /// Whether its victims run an `on_evict` body (contract 0.19).
    on_evict: bool,
    /// Its `on_evict` body holds a `keep` (contract 0.34), and the victims whose bodies have not
    /// ended, set aside to be put back.
    keep: bool,
    aside: HashMap<i64, Ent>,
    used: i64,
    unheld: i64,
    stamp: i64,
    entries: HashMap<i64, Ent>,
    victims: std::collections::BTreeMap<Place, i64>,
}

/// A counted resource of a timeline (contract 0.18): its capacity and the units held.
struct Res {
    capacity: i64,
    used: i64,
}

/// What a lane waits on: member m of a cache, as (name, "", m), or of a resource, as ("", name,
/// m) (a name is an identifier, never empty; m 0 for one declared without `count`, contract
/// 0.31). Until contract 0.29 the first was a cache and one of its tiers.
type Waitable<'a> = (&'a str, &'a str, i64);

/// A cache's fill at an instant (P7 (h)): its used (bytes, or entries when it counts them), its
/// entries, and its capacity, summed over the copies a report merges.
#[derive(Debug, Clone, Copy, Default, PartialEq, serde::Serialize, serde::Deserialize)]
pub struct CacheFill {
    pub used: i64,
    pub entries: u64,
    pub capacity: Option<i64>,
    pub bytes: bool,
}

/// What a timeline's walk tallies for the run's report (stage 6 of brief item 83 (i), P7 (h)):
/// the recompute part of its `compute`s planned at or after time zero, and how many had one;
/// each cache's fill when the walk first issued an op planned at or past W (none without a
/// window; a lane whose op planned before W has not completed has not yet done what follows it)
/// and at its end, by name (`NAME[i]` for a member of a counted cache).
#[derive(Debug, Clone, Default, PartialEq, serde::Serialize, serde::Deserialize)]
pub struct Tally {
    pub recompute_ns: i64,
    pub recomputes: u64,
    pub at_w: BTreeMap<String, CacheFill>,
    pub at_end: BTreeMap<String, CacheFill>,
    /// Each `count`'s sum (contract 0.39), and each keyed measured group's judged instances
    /// that nothing closed (a turn the cut at W + M left open), by measure.
    #[serde(default)]
    pub counts: BTreeMap<String, Count>,
    #[serde(default)]
    pub open: BTreeMap<String, u64>,
    /// When the last lane ends, ns from time zero: how long the timeline lasts as walked.
    #[serde(default)]
    pub last_end: i64,
    /// Under `aeiou dry-run --instances` (`INSTANCES`): each judged measured-group instance, a
    /// JSON object, in no set order.
    #[serde(skip)]
    pub instances: Vec<serde_json::Value>,
}

/// `aeiou dry-run --instances`: set, each judged measured-group instance is recorded in the
/// tally, with the values of these bindings where it ended (a diagnostic, brief item 90).
pub static INSTANCES: std::sync::OnceLock<Vec<String>> = std::sync::OnceLock::new();

/// The barrier a `hook` of `host` or `run` scope stands between (contract 0.41).
pub fn hook_barrier(scope: crate::ast::HookScope) -> &'static str {
    match scope {
        crate::ast::HookScope::Run => "global",
        _ => "host",
    }
}

/// A `count`'s sum from time zero on, and its part where the lane's demand clock was in the
/// judged window (contract 0.39), every instant without a window, as a measured group's.
#[derive(Debug, Clone, Copy, Default, PartialEq, serde::Serialize, serde::Deserialize)]
pub struct Count {
    pub total: i64,
    pub judged: i64,
}

impl Tally {
    /// Another walk's (another copy's, another host's) added in.
    pub fn add(&mut self, o: &Tally) {
        self.recompute_ns = self.recompute_ns.saturating_add(o.recompute_ns);
        self.recomputes += o.recomputes;
        self.last_end = self.last_end.max(o.last_end);
        for (k, c) in &o.counts {
            let m = self.counts.entry(k.clone()).or_default();
            m.total = m.total.saturating_add(c.total);
            m.judged = m.judged.saturating_add(c.judged);
        }
        for (k, n) in &o.open {
            *self.open.entry(k.clone()).or_default() += n;
        }
        self.instances.extend(o.instances.iter().cloned());
        for (mine, theirs) in [(&mut self.at_w, &o.at_w), (&mut self.at_end, &o.at_end)] {
            for (k, f) in theirs {
                let m = mine.entry(k.clone()).or_insert(CacheFill { capacity: Some(0), bytes: f.bytes, ..Default::default() });
                m.used = m.used.saturating_add(f.used);
                m.entries += f.entries;
                m.capacity = m.capacity.zip(f.capacity).map(|(a, b)| a.saturating_add(b));
            }
        }
    }
}

/// What a lane holds under a name (contract 0.18): a tier's entries, or a resource's units.
#[derive(Clone)]
enum Hold<'a> {
    Tier { cache: &'a str, member: i64, keys: Vec<i64> },
    Resource { name: &'a str, member: i64, n: i64 },
}

/// An object's field values by name, a few, searched in order (brief item 94: a hash map was
/// built and dropped for every object op).
#[derive(Clone, Default)]
struct Fields<'a>(Vec<(&'a str, Value<'a>)>);

impl<'a> Fields<'a> {
    fn get(&self, name: &str) -> Option<&Value<'a>> {
        self.0.iter().find(|(n, _)| *n == name).map(|(_, v)| v)
    }

    /// A field named twice keeps its last value, as a map's insert does.
    fn insert(&mut self, name: &'a str, v: Value<'a>) {
        match self.0.iter_mut().find(|(n, _)| *n == name) {
            Some(e) => e.1 = v,
            None => self.0.push((name, v)),
        }
    }
}

impl<'a> FromIterator<(&'a str, Value<'a>)> for Fields<'a> {
    fn from_iter<I: IntoIterator<Item = (&'a str, Value<'a>)>>(it: I) -> Self {
        let mut f = Fields::default();
        for (n, v) in it {
            f.insert(n, v);
        }
        f
    }
}

#[derive(Clone)]
struct ScopeLevel<'a> {
    bindings: HashMap<&'a str, Binding<'a>>,
    /// The `array`s this body computed (contract 0.15), by name.
    arrays: HashMap<&'a str, Arc<[Value<'a>]>>,
    body: &'a [Node],
    depth: usize,
}

/// Entries `Vm::at_cache` holds before it sheds the half with the smaller indices: an `x @ i`
/// chain reaches back from the current index, so the recent entries are the ones that keep
/// its evaluation shallow (a conversation of a thousand turns recomputed from its start
/// overflowed the stack, 2026-10-02).
const AT_CACHE_MAX: usize = 1 << 16;

/// `Vm::at_cache`'s key: the definition, the index, and the indices of the enclosing loops.
type AtKey = (usize, i64, Vec<i64>);

/// A value by `AtKey`, with its place among the inserts; `None` when the definition has no value
/// there (`EvalError::BelowFrom`), kept only by `Vm::at_deep`.
type AtMap<'a> = HashMap<AtKey, (Option<Value<'a>>, u64)>;

/// The bytes of stack nested `x @ i` evaluations may take before the innermost is put off and
/// evaluated from the outermost's frame (`Vm::at_deep`): an eighth of a thread's 2 MiB, the
/// smallest stack a walk runs on, the rest left to what holds the walk and to the one
/// definition being evaluated at the limit.
const AT_STACK: usize = 256 << 10;

/// The values of `x @ i` already evaluated. A full cache sheds half its entries, those with
/// the smaller indices, and of entries with the same index the ones inserted first; the
/// half is found by selection, so an insert costs O(1) amortized however the indices are
/// spread. (Entries with the index at the cut were all kept, so when most indices were
/// equal, an `at` in a short loop nested in a long one, nothing was shed: every insert then
/// sorted the whole cache, and it grew without bound; RC1 review.)
///
/// A sub-actor starts with its parent's (`share`), which hold for it: a key names every loop
/// the value depends on. They are handed over in `base`, never written again and never copied
/// for a fork: a share moves `map` onto it, taking in the layers no more than twice its size, so
/// each layer is over twice the next, there are at most 17, and an entry is copied a number of
/// times that grows with the logarithm of the cache, however many forks there are (RC2 review:
/// a sub-actor started empty, so each evaluated a chain from its start again).
#[derive(Clone, Default)]
struct AtCache<'a> {
    base: Vec<Arc<AtMap<'a>>>,
    map: AtMap<'a>,
    /// Inserts so far: an entry's order among those of its index.
    seq: u64,
}

impl<'a> AtCache<'a> {
    fn get(&self, k: &AtKey) -> Option<Option<Value<'a>>> {
        self.map.get(k).or_else(|| self.base.iter().rev().find_map(|m| m.get(k))).map(|(v, _)| v.clone())
    }

    fn insert(&mut self, k: AtKey, v: Option<Value<'a>>) {
        if self.map.len() >= AT_CACHE_MAX {
            Self::shed(&mut self.map);
        }
        self.seq += 1;
        self.map.insert(k, (v, self.seq));
    }

    fn shed(map: &mut AtMap<'a>) {
        let mut order: Vec<(i64, u64)> = map.iter().map(|(k, (_, s))| (k.1, *s)).collect();
        let half = order.len() / 2;
        let (_, &mut cut, _) = order.select_nth_unstable(half);
        map.retain(|k, (_, s)| (k.1, *s) >= cut);
    }

    /// What a sub-actor starts with: every value held here, `map` empty.
    fn share(&mut self) -> AtCache<'a> {
        if !self.map.is_empty() {
            let mut top = std::mem::take(&mut self.map);
            let mut held: usize = self.base.iter().map(|m| m.len()).sum();
            while let Some(m) = self.base.pop_if(|m| m.len() <= 2 * top.len() || held + top.len() > AT_CACHE_MAX) {
                held -= m.len();
                let mut m = Arc::try_unwrap(m).unwrap_or_else(|m| (*m).clone());
                m.extend(top);
                top = m;
            }
            if top.len() > AT_CACHE_MAX {
                Self::shed(&mut top);
            }
            self.base.push(Arc::new(top));
        }
        AtCache { base: self.base.clone(), map: AtMap::default(), seq: self.seq }
    }

    #[cfg(test)]
    fn len(&self) -> usize {
        self.map.len()
    }
}

/// An active `x @ i` evaluation: frame `frame` reads as `idx`, sibling lets of `body` are
/// re-evaluated at that index and memoized. Names resolve as they do where the definition
/// is written: a `ref` to the nearest `let` of `body` before `pos` (the definition being
/// evaluated), else to a binding of the scopes below `level` (the scope of `body`), never to
/// one of a body nested inside it that the `at` happened to be evaluated from.
struct Shift<'a> {
    frame: usize,
    idx: i64,
    body: &'a [Node],
    level: usize,
    pos: usize,
    /// By position in `body`.
    memo: HashMap<usize, Value<'a>>,
}

/// An `x @ i` as `Vm::at` resolves it: index `idx` of loop frame `frame`, the definition `def` at
/// `pos` of the body of scope `level`. The frames outside `frame` are read as they stand: a
/// definition names only what its own body or one around it binds, so under nested shifts the
/// frame goes outward, and none outside the innermost is shifted.
#[derive(Clone, Copy)]
struct AtLink<'a> {
    level: usize,
    frame: usize,
    pos: usize,
    def: &'a ExprLike,
    idx: i64,
}

#[derive(Debug, Clone)]
struct FileState {
    pos: i64,
    size: Option<i64>,
    /// An `as_written` object, as other walks' writes to it are asked for (`writers.rs`).
    as_written: Option<Named>,
    capped: bool,
    /// Opened with `APPEND`: where the next write goes, the end of the file as known.
    append: Option<i64>,
    /// A directory listed to its end since it was opened or rewound.
    listed: bool,
    /// In a timeline's lane, who opened it.
    by: OpenedBy,
}

/// Who opened a file a timeline's lane has open: a run gives a lane the actor's files open where
/// the timeline begins, and none of another lane's, which issues on its own time (2026-12-30).
#[derive(Debug, Clone, Copy, PartialEq)]
enum OpenedBy {
    /// This walk itself (every actor's and sub-actor's file outside a timeline).
    Here,
    /// The actor, before the timeline.
    Actor,
    /// The lane that forked or submitted this one.
    Lane,
}

/// The files a new lane of a timeline has open: those of its parent (`by`) under who opened them.
fn lane_files(open: &mut HashMap<Arc<str>, FileState>, by: OpenedBy) {
    for s in open.values_mut().filter(|s| s.by == OpenedBy::Here) {
        s.by = by;
    }
}

impl FileState {
    /// A write at the position (none `positioned`), or an `APPEND` one at the end, ended at `end`.
    fn wrote_to(&mut self, end: i64, positioned: bool) {
        if !positioned {
            self.pos = end;
        }
        if let Some(e) = &mut self.append {
            *e = end;
        }
    }
}

/// A handle resolved to something an op can name.
#[derive(Debug, Clone)]
struct Target {
    path: Arc<str>,
    size: Option<i64>,
    /// An `as_written` object, as other walks' writes to it are asked for (`writers.rs`).
    as_written: Option<Named>,
    seed: u64,
    /// For a dataset directory: the entries a `readdir` is expected to return, when computable.
    entries: Option<i64>,
    /// An inventory read under `--subset`: reads are issued no further than `size`.
    capped: bool,
    /// A namespace that declares its content (contract 0.41): its index, and the object's
    /// integer fields when the content reads them (contract 0.42).
    content: Option<(usize, Option<Arc<[i64]>>)>,
}

/// An `as_written` object as this walk's own writes leave it: where the furthest ends, and when
/// the walk last set its size whatever was in it, before which no walk's writes count.
#[derive(Debug, Clone)]
struct Own<'a> {
    end: i64,
    cut: Option<Arc<(Stands, Vec<(&'a str, i64)>)>>,
    /// The walk took the name away (an unlink, a rename of it): it has written nothing there
    /// since, and `cut` is when.
    gone: bool,
}

/// The names taken away of which a walk remembers when, for a file it makes there again: few, for
/// every fork copies them.
const GONE: usize = 32;

/// What a sub-actor starts from: the parent's position (frames, with the fork's frame last),
/// its visible bindings, open files, as-written sums, and the sub-actor body. Cloned once per
/// sub-actor thread by a forking sink.
#[derive(Clone)]
pub struct Snapshot<'m, 'a> {
    model: &'m Model<'a>,
    template: &'a str,
    actor: i64,
    actor_count: i64,
    frames: Vec<Frame<'a>>,
    scopes: Vec<ScopeLevel<'a>>,
    phases: Vec<Arc<str>>,
    open: HashMap<Arc<str>, FileState>,
    written: HashMap<Arc<str>, Own<'a>>,
    at_cache: AtCache<'a>,
    body: &'a [Node],
}

enum EvalError {
    BelowFrom,
    /// An `x @ i` past `AT_STACK`, put off to the outermost one, which finds it in
    /// `Vm::at_put_off` (`Vm::at_deep`); never seen outside an `x @ i`.
    Deep,
    Other(anyhow::Error),
}

impl From<anyhow::Error> for EvalError {
    fn from(e: anyhow::Error) -> Self {
        EvalError::Other(e)
    }
}

type ER<T> = std::result::Result<T, EvalError>;

fn other<T>(msg: impl Into<String>) -> ER<T> {
    Err(EvalError::Other(anyhow!(msg.into())))
}

/// A count the walk goes by, refused below 0; 0 is none.
fn not_negative(what: &str, n: i64) -> ER<i64> {
    if n < 0 {
        return other(format!("{what} {n}"));
    }
    Ok(n)
}

/// What the walk hands its driver next. An `Op` or a `Control` comes with the position it was
/// issued from; a `Fork` must be answered before the next call: `snapshot` and `accept_fork`
/// to run the sub-actors elsewhere, or `inline_fork` to walk them here in index order.
pub enum Event<'e, 'a> {
    Op(Op<'e>, OpCtx<'e>),
    Control(Control<'a>, OpCtx<'e>),
    Fork(ForkKind<'a>),
    /// A `trace` node at this position.
    Trace(Arc<crate::trace::TraceFile>, OpCtx<'e>),
    /// A `span` outside a timeline (contract 0.24): its begin, with its name, or its end. The
    /// run times its body between the two; a timeline's spans go by `tl_step`.
    Span(Option<&'a str>),
}

/// `Event` before the borrows are taken: what `step` found.
enum Next<'a> {
    /// A `timeline` was entered: `next` walks its lanes.
    Timeline,
    Op,
    Control(Control<'a>),
    Fork(ForkKind<'a>),
    Trace(Arc<crate::trace::TraceFile>),
    /// A lane cannot go on until a release (contract 0.18): the statement runs again then.
    Block,
    /// A `submit` (contract 0.20): its workers, whether its span waits for it (`join`, contract
    /// 0.26), and its body.
    Submit(&'a str, bool, &'a [Node]),
    /// A `span` of a timeline's lane was entered, by name and the workers whose staging its
    /// reads draw on (contract 0.21), and a keyed one's key and close (contract 0.39), or its
    /// body ended (contract 0.20).
    SpanBegin(&'a str, Option<&'a str>, Option<(i64, bool)>),
    SpanEnd,
    /// An `answered` has submitted its keys' bodies (contract 0.34): the lane waits for them.
    AnswerWait,
}

/// Where a timeline's event came from (`Vm::timeline_at`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct TlAt {
    /// The executor lane's key: lanes of one key issue one after another (`Lane::exec`).
    pub exec: (u8, i64, i64),
    /// The lane's planned time, in ns from the timeline's start.
    pub plan: i64,
    /// The lane's index in its timeline, what `Vm::feed` takes.
    pub lane: usize,
    /// An op the driver is to feed the completion of (`Vm::order_from_run`, in a timeline
    /// whose `order` is `run`).
    pub fed: bool,
}

/// Where a walk's fed clocks come from, for its timelines of `order: "run"` (contract 0.30),
/// and, since contract 0.34, each op's answer.
pub type OrderLog = Box<dyn FnMut() -> Result<crate::order::Fed> + Send>;

/// A body of an `answered` on its worker lane (contract 0.34): its key, whether the plan has it
/// present, whether every answering op of it so far succeeded, and where its result goes.
#[derive(Clone)]
struct AnswerSlot {
    value: i64,
    planned: bool,
    ok: bool,
    results: Arc<Mutex<Vec<(i64, bool)>>>,
}

/// An `answer` whose op was issued (contract 0.34): the errors that match, its two bodies, and
/// whether a walk nobody feeds takes it as matching.
struct Branch<'a> {
    errno: &'a [String],
    then: &'a [Node],
    otherwise: &'a [Node],
    plan: bool,
}

/// An eviction lane of a cache whose `on_evict` body holds a `keep` (contract 0.34): the cache
/// member, and whether a `keep` ran.
struct KeepSlot<'a> {
    w: Waitable<'a>,
    kept: bool,
}

#[derive(Default)]
enum OrderSrc {
    /// Nobody feeds: such a timeline is walked as the plan.
    #[default]
    None,
    /// The driver feeds each op's completion (`Vm::feed`).
    Run,
    /// A run's log: for each op in planned order, the fed clock less the op's planned time.
    Log(OrderLog),
}

/// An executor lane's key (`Lane::exec`).
pub type Exec = (u8, i64, i64);

/// Where a walk notes what its timelines do to their lanes (`Vm::note_lanes`).
pub type Notes = Arc<Mutex<Vec<TlNote>>>;

/// What a timeline's walk did to its lanes, for the planner (`plan.rs`), given only when asked
/// for (`Vm::note_lanes`): the ops' order across lanes the run must keep beyond path order.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum TlNote {
    /// Lane `parent` forked `kids` at `plan`; a joined parent waits for them to end.
    Fork { parent: Exec, kids: Vec<Exec>, join: bool, plan: i64 },
    /// Lane `parent` submitted a body to worker lane `worker` of the timeline's workers `workers`
    /// (by declaration order), whose `staging` is in bytes.
    /// With `join` (contract 0.26) the span `parent` is in waits for the body.
    Submit { parent: Exec, worker: Exec, workers: usize, name: Arc<str>, staging: i64, join: bool, plan: i64 },
    /// A submitted body has ended: every op of it is before this on its worker lane `worker`,
    /// whose bodies are walked one after another in the order submitted. `parent`: the lane
    /// whose span waits for it (`join`).
    BodyEnd { parent: Option<Exec>, worker: Exec, plan: i64 },
    /// An eviction batch started its victims on `lanes` at `plan`: by a store of lane `parent`,
    /// or at a tick (`None`).
    Evict { parent: Option<Exec>, lanes: Vec<Exec>, plan: i64 },
    /// A lane of the timeline's body ended at `plan` (worker and eviction lanes go on).
    End { lane: Exec, plan: i64 },
    /// Lane `lane` entered span `name` at `plan`, or left the span it entered last (contract
    /// 0.20): what a run measures D over (`exec.rs`).
    /// Its reads draw on the staging of the timeline's workers `staging` (by declaration order,
    /// named, and its bytes) while in flight (contract 0.21).
    /// `judged` (contract 0.37): its demand-clock start lies in the timeline's judged window,
    /// or the timeline declares none.
    SpanBegin { lane: Exec, name: Arc<str>, staging: Option<(usize, Arc<str>, i64)>, plan: i64, judged: bool, key: Option<(i64, bool)> },
    SpanEnd { lane: Exec, plan: i64, demand: i64 },
}

/// What a lane's step gave `tl_step`.
enum LaneEv<'a> {
    Op,
    Ctl(Control<'a>),
    Fork(ForkKind<'a>),
    Trace,
    Block,
    End,
    Submit(&'a str, bool, &'a [Node]),
    SpanBegin(&'a str, Option<&'a str>, Option<(i64, bool)>),
    SpanEnd,
    AnswerWait,
}

/// The op the last `Next::Op` describes; `next` lends it out as an `Op`. A `path` of `None`
/// means the op belongs to the `IoSeq` on top of the stack and names its file.
struct Pending<'a> {
    kind: OpKind,
    path: Option<Arc<str>>,
    path2: Option<Arc<str>>,
    offset: i64,
    len: i64,
    bytes: i64,
    aux: u64,
    expect: &'a [String],
    positioned: bool,
    seed: u64,
    capped: bool,
    content: Option<Arc<[u8]>>,
}

/// How many ops a `read`/`write` statement still has to issue.
enum Left {
    Count(i64),
    UntilEof { size: i64, tail_done: bool },
}

/// A `read` or `write` statement in progress: one op per `step` until `left` is exhausted,
/// then the file position is updated (a positioned read or write leaves it alone).
struct IoSeq<'a> {
    kind: OpKind,
    path: Arc<str>,
    seed: u64,
    off: i64,
    len: i64,
    /// The size the statement started with (reads: computes the expected count).
    size: Option<i64>,
    positioned: bool,
    expect: &'a [String],
    /// An `as_written` object, as other walks' writes to it are asked for (`writers.rs`).
    as_written: Option<Named>,
    capped: bool,
    left: Left,
    /// A write's declared content (contract 0.41).
    content: Option<Arc<[u8]>>,
}

/// The walk's explicit stack: what the recursive walk kept on the thread's stack, so the walk
/// can stop between any two events and continue later (`NAPKIN_MATH.md` §4.2: an event loop
/// parks an actor at every blocking call).
enum Cont<'a> {
    /// A body being walked (its `ScopeLevel` is pushed with it and popped when it ends).
    Body { nodes: &'a [Node], i: usize },
    /// A loop whose frame is the last of `frames`: iteration `k` of `iters` is next.
    Loop { body: &'a [Node], from: i64, step: i64, iters: i64, k: i64 },
    /// A fork walked inline (`inline_fork`): a loop over the sub-actors in which every
    /// sub-actor starts from the parent's open files and as-written sums at the fork, and the
    /// parent gets them back unchanged when the last has ended, as a sub-actor's own
    /// `Snapshot` gives it under `run` (`runner/REFERENCE.md` §4, Threads).
    Fork { body: &'a [Node], iters: i64, k: i64, open: HashMap<Arc<str>, FileState>, written: HashMap<Arc<str>, Own<'a>> },
    /// Pop the phase label when the phase body ends.
    PhaseEnd,
    /// A `hook` of `host` or `run` scope (contract 0.41): a barrier of its scope has been
    /// yielded; next the callout (`stage` 0), then a barrier again (1), then done (2).
    Hook { name: &'a str, scope: crate::ast::HookScope, stage: u8 },
    /// A timeline lane's `span` body ended.
    SpanEnd,
    Io(IoSeq<'a>),
    /// An `answered` (contract 0.34): its keys submitted one at a time, each with the frame of
    /// its index pushed while it is (`framed`); then the lane waits for their bodies (`waited`)
    /// and binds the keys that answered present.
    Answered { index: &'a str, workers: &'a str, body: &'a [Node], bind: &'a str, from: i64, n: i64, k: i64, plan: Option<Arc<Vec<i64>>>, results: Arc<Mutex<Vec<(i64, bool)>>>, framed: bool, waited: bool },
}

/// A `parallel` or `loader` the driver has not answered yet.
struct PendingFork<'a> {
    index: &'a str,
    width: i64,
    /// The index's first value and its step (contract 0.31; 0 and 1 for a loader).
    from: i64,
    step: i64,
    loader: bool,
    /// A `parallel` whose parent waits for its sub-actors (all but `join: false`, contract 0.15).
    join: bool,
    body: &'a [Node],
}

/// What a timeline's lanes have published, in planned order: each entry's planned time and
/// values. Shared by the lanes of one timeline, which run one at a time.
struct TlShared<'a> {
    name: &'a str,
    /// By group (contract 0.17; 0 when a `publish` gives none), each group's in planned order.
    entries: HashMap<i64, Vec<(i64, Vec<(&'a str, Value<'a>)>)>>,
    /// Its caches, each by (name, "") (contract 0.16; one layer each since 0.29).
    tiers: HashMap<Waitable<'a>, Tier<'a>>,
    /// Its resources, by name and member (contract 0.18; members 0.31).
    resources: HashMap<(&'a str, i64), Res>,
    /// How many members each cache and each resource has (contract 0.31), by name.
    members: HashMap<Waitable<'a>, i64>,
    /// The lanes waiting on each tier or resource, first come first.
    waiters: HashMap<Waitable<'a>, std::collections::VecDeque<usize>>,
    /// Tiers and resources a step gave room in, with the planned time: their first waiter
    /// tries again then.
    wake: Vec<(Waitable<'a>, i64)>,
    /// Victims a store evicted from a tier with an `on_evict` body, with the planned time
    /// (contract 0.19): the driver gives each its eviction lane.
    evicted: Vec<(Waitable<'a>, i64, Vec<i64>)>,
    /// The sum of the hashes of the `demand`s its lanes have walked, and how many (contract
    /// 0.30).
    demand: (u64, u64),
    /// Its window's judged range of demand-clock starts, `[W, W + M]` (contract 0.37); every
    /// start when it declares none.
    judged: Option<(i64, i64)>,
    /// Each measured group's judged instances, as the walk planned them: (its D on the planned
    /// clock, its D on the demand clock), by measure (contract 0.37).
    groups: BTreeMap<String, Vec<(i64, i64)>>,
    /// The report's tally (`Tally`); `w_taken` once the caches' fill at W is in it.
    tally: Tally,
    w_taken: bool,
}

impl TlShared<'_> {
    /// Each cache's fill now, by name, a counted cache's members `NAME[i]`.
    fn fills(&self) -> BTreeMap<String, CacheFill> {
        self.tiers
            .iter()
            .map(|((name, _, i), t)| {
                let key = if self.members.get(&(*name, "", 0)).copied().unwrap_or(1) > 1 { format!("{name}[{i}]") } else { name.to_string() };
                (key, CacheFill { used: t.used, entries: t.entries.len() as u64, capacity: t.capacity, bytes: t.bytes })
            })
            .collect()
    }
}

/// A tier's eviction, as the driver of its timeline keeps it (contract 0.19): its timed rule
/// and next tick, and its `on_evict` body with what the body starts from.
struct EvictLanes<'m, 'a> {
    /// Its index among the timeline's tiers, in declaration order: an eviction lane's key starts
    /// with it.
    idx: i64,
    timed: Option<(&'a TimedEvict, i64, i64)>,
    body: Option<(Snapshot<'m, 'a>, i64)>,
    batches: i64,
}

/// One lane of a timeline: its walk (`None` once it has ended), its key, the lane that waits
/// for it (a joined `parallel`'s parent), and, while it waits, the sub-actors still running
/// and the latest planned end among those that have ended.
struct Lane<'m, 'a> {
    /// Boxed: a lane that has ended stays in `TlRun::lanes` (its index names it), and an
    /// `answered` submits a body a key, so an inline walk would keep a walk's size for each
    /// (13 GB at the G4 case's end, 2026-12-02).
    vm: Option<Box<Vm<'m, 'a>>>,
    key: Vec<i64>,
    parent: Option<usize>,
    forks: i64,
    wait: i64,
    until: i64,
    /// The latest demand clock of the sub-lanes of the fork it waits on (contract 0.37).
    duntil: i64,
    /// Waiting on a tier or a resource (contract 0.18), out of the heap until woken.
    parked: bool,
    /// Its op is in the run and its completion not yet fed (contract 0.30): out of the heap.
    flight: bool,
    /// A body submitted with `join`: the lane whose span waits for it, and that span's depth
    /// among the lane's; and, on that lane, for each span it is in (outermost first, one a
    /// `gstack` entry, or one more while it stands at a span's end), such bodies not yet ended
    /// and the latest clock one ended at, each span waiting for its own alone; and whether the
    /// lane stands at its innermost span's end, or at an `answered`, waiting for them.
    span_parent: Option<(usize, usize)>,
    bodies: Vec<(usize, i64)>,
    span_wait: bool,
    /// At the same planned time, the order of the lane's kind: 0 an eviction lane (contract
    /// 0.19), before the others; 1 a lane of the timeline's body; 2 a worker lane (contract
    /// 0.20), after them.
    class: u8,
    /// The executor lane it runs on (`plan.rs`): (its class, then a lane of the body by its
    /// number, a worker lane by its workers' index and the submission's ordinal mod `lanes`, an
    /// eviction lane by its tier's index and its victim's place mod `lanes`): lanes of one key
    /// issue their ops one after another, in planned order.
    exec: (u8, i64, i64),
    /// A worker lane's body submitted with `join` (contract 0.26): the executor lane of the
    /// span that waits for it.
    joined: Option<(u8, i64, i64)>,
    /// A judged measured group this lane has left whose joined bodies have not all ended (it
    /// stands at `span_wait`): its measure and its start on both clocks. Its D runs to the last
    /// body's end, as the run's does (contract 0.26).
    ended: Option<(&'a str, i64, i64)>,
}

/// A timeline being walked: its lanes, a heap of (planned time, lane key, order put, lane)
/// for those ready, and the lane running now.
struct TlRun<'m, 'a> {
    shared: Arc<Mutex<TlShared<'a>>>,
    /// Its lanes' draws keyed with the actor instance left out (`keyed: "lanes"`, contract 0.31):
    /// `Vm::lane_keys`.
    lane_keys: Option<usize>,
    lanes: Vec<Lane<'m, 'a>>,
    /// (planned time, 0 for an eviction lane and 1 for the others, lane key, order put, lane)
    heap: BinaryHeap<Reverse<(i64, u8, Vec<i64>, u64, usize)>>,
    seq: u64,
    cur: Option<usize>,
    /// What it did to its lanes, when asked for (`Vm::note_lanes`).
    notes: Option<Notes>,
    /// Its tiers' eviction (contract 0.19), by cache and tier, in declaration order.
    evict: Vec<(Waitable<'a>, EvictLanes<'m, 'a>)>,
    /// A walk that evaluates a timed tier's `when` and `count` (parameters, literals, `tier`).
    eval: Option<Box<Vm<'m, 'a>>>,
    /// Its workers (contract 0.20), in declaration order: name, lanes, staging bytes, and the
    /// submissions so far.
    workers: Vec<(&'a str, i64, i64, i64)>,
    /// Its order follows the run (contract 0.30, `order: "run"`, in a walk that is fed): a
    /// lane's clock after an op is what the op's completion is fed as.
    fed: bool,
    /// The latest clock a lane was stepped at: a clock fed is past it, so the order of the
    /// steps is the order of the lanes' (clock, kind, key) whenever each was fed.
    w: i64,
    /// The lane whose op was given last and is neither fed nor in flight yet: fed before the
    /// next step, at its own clock, it goes on where it stands.
    await_feed: Option<usize>,
    /// Lanes in flight.
    flights: usize,
    /// Why the last step gave nothing though lanes remain: the clock of the lane next to step,
    /// past the bound, or `None` when every lane left waits to be fed.
    waiting: Option<Option<i64>>,
    /// Under run order, the lanes of each worker or eviction executor lane not yet ended, in
    /// the order started: the executor issues them one after another, so the first alone is
    /// walked, the next from the later of its own clock and the first's end.
    chains: HashMap<Exec, std::collections::VecDeque<usize>>,
    names: Names<'a>,
}

/// Under run order, the names the submitted bodies and the eviction lanes not yet ended make and
/// remove, so an op planned before such a lane has got to its own finds the name as the books have
/// it: a store is in a cache's books when it is submitted, and its file is there only when its
/// body has run. A timed eviction passes over a victim whose file is still to be made
/// (`TlRun::unmade`), and an op waits for the lane that makes its file (`TlRun::awaits`). A lane
/// is read, its body walked aside, only when one of the two asks.
#[derive(Default)]
struct Names<'a> {
    /// The lanes not yet ended, by index.
    lanes: HashMap<usize, Unended<'a>>,
    /// Those not yet read: the submitted bodies, and the eviction lanes.
    unread: [Vec<usize>; 2],
    /// The submitted bodies not yet ended, by the planned time each was submitted at.
    bodies: std::collections::BTreeSet<(i64, usize)>,
    /// Of those read, the lanes that make a name, and the eviction lanes that remove one.
    made: HashMap<u64, Vec<usize>>,
    gone: HashMap<u64, Vec<usize>>,
    /// The eviction lanes not yet ended.
    evictions: usize,
    /// The lanes an op waits for, each with the lanes that wait, and every lane that waits.
    waits: HashMap<usize, Vec<usize>>,
    stalled: std::collections::HashSet<usize>,
}

/// A lane of `Names`: what a walk of its body starts from.
struct Unended<'a> {
    from: BodyFrom<'a>,
    /// The planned time it began at.
    at: i64,
    /// The names it makes and those it removes, once read.
    names: Option<(Vec<u64>, Vec<u64>)>,
    /// No eviction lane before it removes a name it makes: it may begin.
    clear: bool,
    /// The name it made last, which its own `rename` then moves.
    last: u64,
}

enum BodyFrom<'a> {
    Submitted(Box<Submitted<'a>>),
    /// The cache of `TlRun::evict`, and the victim.
    Evicted(usize, i64),
}

/// Where a submitted body began, kept beside its lane at every submission and used at few: what
/// its walk leaves as it was, the first frames, scopes, and phases of its lane, is not copied but
/// counted, and what it may change is shared until it does (RC3: a copy of it all was a fifth
/// more of the planner's time).
struct Submitted<'a> {
    body: &'a [Node],
    frames: usize,
    scopes: usize,
    phases: usize,
    open: HashMap<Arc<str>, FileState>,
    written: HashMap<Arc<str>, Own<'a>>,
    prevs: Arc<HashMap<usize, PrevSlot<'a>>>,
}

/// The name an op makes, and the one it needs there: none when it expects ENOENT, its absence
/// being then an answer the abstract has said what to do with.
fn makes_needs(op: &Op) -> (Option<u64>, Option<u64>) {
    use crate::gate::name_of;
    let there = || (!op.expect.iter().any(|e| e == "ENOENT")).then(|| name_of(op.path));
    match op.kind {
        OpKind::Open if crate::backend::open_flags(op.aux) & libc::O_CREAT != 0 => (Some(name_of(op.path)), None),
        OpKind::Mkdir => (Some(name_of(op.path)), None),
        OpKind::Rename => (op.path2.map(name_of), there()),
        OpKind::Open | OpKind::Unlink | OpKind::Stat | OpKind::Access | OpKind::Truncate | OpKind::Rmdir | OpKind::Readdir => (None, there()),
        _ => (None, None),
    }
}

impl<'m, 'a> TlRun<'m, 'a> {
    /// Under run order, lane `l`, a submitted body or an eviction lane, is not ended.
    fn unended(&mut self, l: usize, from: BodyFrom<'a>) {
        if self.fed {
            let evicted = matches!(from, BodyFrom::Evicted(..));
            self.names.evictions += evicted as usize;
            let at = self.lanes[l].vm.as_ref().map_or(0, |v| v.clock);
            self.names.unread[evicted as usize].push(l);
            if !evicted {
                self.names.bodies.insert((at, l));
            }
            self.names.lanes.insert(l, Unended { from, at, names: None, clear: evicted, last: 0 });
        }
    }

    /// What the ops of a body not begun, or of an eviction of `from`'s victim, do to names, each
    /// given to `see`: walked aside, issuing nothing. They are a function of where the body
    /// stands (V35, V36) but for an `answer`'s choice, so both bodies of one are walked: a wait
    /// for a name it then does not make only ends later.
    /// `l` is the lane whose body it is.
    fn walk_aside(&self, l: usize, from: &BodyFrom<'a>, mut see: impl FnMut(&Op)) {
        for hit in [false, true] {
            let mut vm = match from {
                BodyFrom::Submitted(b) => {
                    let v = self.lanes[l].vm.as_ref().expect("a lane of `Names` has not ended");
                    let mut vm = Vm::resume(Vm::snapshot_of(v.model, v.template, v.actor, v.actor_count, &v.frames[..b.frames], &v.scopes[..b.scopes], &v.phases[..b.phases], &b.open, &b.written, v.at_shared(), b.body));
                    vm.prev_slots = b.prevs.clone();
                    vm.key_memo = v.key_memo.clone();
                    vm.start(b.body);
                    vm
                }
                BodyFrom::Evicted(i, victim) => {
                    let (w, e) = &self.evict[*i];
                    let snap = &e.body.as_ref().expect("an eviction lane has its body").0;
                    let mut vm = Vm::resume(snap.clone());
                    vm.victim = Some(*victim);
                    vm.victim_member = w.2;
                    vm.keep = Some(KeepSlot { w: *w, kept: false });
                    vm.start(snap.body);
                    vm
                }
            };
            vm.tl = Some(self.shared.clone());
            vm.lane_keys = self.lane_keys;
            let mut branched = false;
            // a statement that fails here fails the run when the lane itself gets to it
            while let Ok(LaneEv::Op) = vm.lane_next() {
                see(&vm.current().0);
                let answer = vm.branch.as_ref().and_then(|b| hit.then(|| b.errno[0].clone()));
                branched |= vm.branch.is_some();
                if vm.apply_answer(answer.as_deref()).is_err() {
                    break;
                }
            }
            if !branched {
                break;
            }
        }
    }

    /// The names lane `l` makes and removes, read.
    fn read_names(&mut self, l: usize) {
        let Some(u) = self.names.lanes.get(&l).filter(|u| u.names.is_none()) else { return };
        let (mut made, mut gone) = (Vec::new(), Vec::new());
        self.walk_aside(l, &u.from, |op| {
            let (makes, needs) = makes_needs(op);
            made.extend(makes);
            gone.extend(needs.filter(|_| matches!(op.kind, OpKind::Unlink | OpKind::Rmdir)));
        });
        for (names, by) in [(&mut made, &mut self.names.made), (&mut gone, &mut self.names.gone)] {
            names.sort_unstable();
            names.dedup();
            for n in names.iter() {
                by.entry(*n).or_default().push(l);
            }
        }
        self.names.lanes.get_mut(&l).unwrap().names = Some((made, gone));
    }

    fn read_bodies(&mut self) {
        for b in std::mem::take(&mut self.names.unread[0]) {
            self.read_names(b);
        }
    }

    /// Under run order, whether victim `k` of the cache `i` of `evict`, stored at `stored`, has a
    /// file still to be made: a submitted body not yet ended makes a name its `on_evict` body
    /// removes, whatever that expects. One stored before every such body was submitted is not
    /// looked at, so a tick costs what is in flight, not what it evicts.
    fn unmade(&mut self, i: usize, k: i64, stored: i64) -> bool {
        if self.evict[i].1.body.is_none() || self.names.bodies.first().is_none_or(|(at, _)| stored < *at) {
            return false;
        }
        self.read_bodies();
        let mut found = false;
        self.walk_aside(0, &BodyFrom::Evicted(i, k), |op| {
            found |= matches!(op.kind, OpKind::Unlink | OpKind::Rmdir) && self.names.made.contains_key(&crate::gate::name_of(op.path));
        });
        found
    }

    /// The lane whose end the op lane `l` stands at waits for, under run order: a submitted body
    /// that is to make the name the op needs, or, for a body about to begin and for a name a
    /// lane makes itself, an eviction lane that is to remove one it makes. A body and an
    /// eviction lane wait only for those begun before them, as their executor lanes' queues
    /// do, and those wait for no lane of the timeline's body, so no wait closes on itself.
    fn awaits(&mut self, l: usize) -> Option<usize> {
        if self.names.lanes.is_empty() {
            return None;
        }
        let class = self.lanes[l].class;
        let mut begins = false;
        let (makes, mut needs) = makes_needs(&self.lanes[l].vm.as_ref().unwrap().current().0);
        if class == 2 {
            let u = self.names.lanes.get_mut(&l).unwrap();
            begins = !u.clear;
            needs = needs.filter(|n| *n != u.last);
            u.last = makes.unwrap_or(u.last);
        }
        let before = |v: Option<&Vec<usize>>| v.into_iter().flatten().copied().filter(|b| class == 1 || *b < l).max();
        if self.names.evictions > 0 && (begins || class == 1 && makes.is_some()) {
            for e in std::mem::take(&mut self.names.unread[1]) {
                self.read_names(e);
            }
            let on = if begins {
                self.read_names(l);
                let made = &self.names.lanes[&l].names.as_ref().unwrap().0;
                made.iter().filter_map(|n| before(self.names.gone.get(n))).max()
            } else {
                before(self.names.gone.get(&makes.unwrap()))
            };
            if on.is_some() {
                return on;
            }
        }
        if begins {
            self.names.lanes.get_mut(&l).unwrap().clear = true;
        }
        let n = needs?;
        self.read_bodies();
        before(self.names.made.get(&n))
    }

    /// Lane `l` ended at `end`: its names are as it left them, and the lanes that waited for it
    /// go on from there.
    fn named(&mut self, l: usize, end: i64) {
        let Some(u) = self.names.lanes.remove(&l) else { return };
        self.names.evictions -= matches!(u.from, BodyFrom::Evicted(..)) as usize;
        self.names.bodies.remove(&(u.at, l));
        if let Some((made, gone)) = u.names {
            for (names, by) in [(made, &mut self.names.made), (gone, &mut self.names.gone)] {
                for n in names {
                    if let Some(v) = by.get_mut(&n) {
                        v.retain(|x| *x != l);
                        if v.is_empty() {
                            by.remove(&n);
                        }
                    }
                }
            }
        }
        for x in self.names.waits.remove(&l).unwrap_or_default() {
            let v = self.lanes[x].vm.as_mut().expect("a lane that waits has not ended");
            v.clock = v.clock.max(end);
            self.ready(x);
        }
    }

    /// A new worker or eviction lane is ready, or under run order waits its turn on its
    /// executor lane.
    fn begin(&mut self, l: usize) {
        if self.fed {
            let q = self.chains.entry(self.lanes[l].exec).or_default();
            q.push_back(l);
            if q.len() > 1 {
                return;
            }
        }
        self.ready(l);
    }

    /// Lane `l`'s op completed at `at`: its clock is `at`, or just past the clock the walk
    /// has reached when that is later. Fed its own clock before another step, it goes on
    /// where it stands, as a walk nobody feeds. The clock given.
    fn feed(&mut self, l: usize, at: i64, answer: Option<&str>) -> Result<i64> {
        let w = self.w;
        if self.lanes.get(l).and_then(|x| x.vm.as_ref()).is_none() {
            bail!("lane {l} fed, which is not a lane of the timeline or has ended");
        }
        if self.await_feed != Some(l) && !self.lanes[l].flight {
            bail!("lane {l} fed, which has no op in the run");
        }
        // its op's answer, before the lane steps again (contract 0.34)
        let vm = self.lanes[l].vm.as_mut().unwrap();
        vm.apply_answer(answer)?;
        if self.await_feed == Some(l) {
            self.await_feed = None;
            if at <= vm.clock {
                return Ok(vm.clock);
            }
            vm.clock = at.max(w.saturating_add(1));
            let c = vm.clock;
            self.cur = None;
            self.ready(l);
            return Ok(c);
        }
        if !self.lanes[l].flight {
            bail!("lane {l} fed, which has no op in the run");
        }
        let vm = self.lanes[l].vm.as_mut().unwrap();
        vm.clock = at.max(w.saturating_add(1)).max(vm.clock);
        let c = vm.clock;
        self.lanes[l].flight = false;
        self.flights -= 1;
        self.ready(l);
        Ok(c)
    }

    fn ready(&mut self, l: usize) {
        let lane = &self.lanes[l];
        let t = lane.vm.as_ref().map_or(0, |v| v.clock);
        self.seq += 1;
        self.heap.push(Reverse((t, lane.class, lane.key.clone(), self.seq, l)));
    }

    /// Each victim's eviction lane (contract 0.19): victim i of the batch on lane i mod `lanes`,
    /// its key (the tier's index, the batch, the lane, its place on the lane), at `at`.
    fn spawn_evictions(&mut self, w: Waitable<'a>, at: i64, keys: Vec<i64>, parent: Option<Exec>) {
        let Some(cache) = self.evict.iter().position(|(x, _)| *x == w) else { return };
        let e = &mut self.evict[cache].1;
        let Some((snap, lanes)) = &e.body else { return };
        let (idx, batch, lanes, snap) = (e.idx, e.batches, *lanes, snap.clone());
        e.batches += 1;
        let keep = self.shared.lock().unwrap().tiers.get(&w).is_some_and(|t| t.keep);
        if let Some(n) = &self.notes {
            let lanes = (0..(keys.len() as i64).min(lanes)).map(|i| (0, idx, i)).collect();
            n.lock().unwrap().push(TlNote::Evict { parent, lanes, plan: at });
        }
        for (i, k) in keys.into_iter().enumerate() {
            let i = i as i64;
            let mut kid = Vm::resume(snap.clone());
            kid.tl = Some(self.shared.clone());
            kid.lane_keys = self.lane_keys;
            kid.clock = at;
            kid.dclock = at;
            kid.lane = self.lanes.len();
            kid.victim = Some(k);
            kid.victim_member = w.2;
            kid.keep = keep.then_some(KeepSlot { w, kept: false });
            kid.start(snap.body);
            self.lanes.push(Lane { vm: Some(Box::new(kid)), key: vec![idx, batch, i % lanes, i / lanes], parent: None, forks: 0, wait: 0, until: 0, duntil: 0, parked: false, flight: false, span_parent: None, bodies: Vec::new(), span_wait: false, class: 0, exec: (0, idx, i % lanes), joined: None, ended: None });
            let l = self.lanes.len() - 1;
            self.unended(l, BodyFrom::Evicted(cache, k));
            self.begin(l);
        }
    }

    /// The next tick of a timed cache, if it has one.
    fn next_tick(&self) -> Option<i64> {
        self.evict.iter().filter_map(|(_, e)| e.timed.map(|(_, _, next)| next)).min()
    }

    /// The ticks due at or before `upto`, in planned order (a tie to the tier declared first):
    /// each evicts, when its `when` holds, its `count` victims least in order that no lane
    /// holds, and starts their eviction lanes at the tick; under run order one whose file is
    /// still to be made is no victim (`unmade`).
    fn ticks(&mut self, upto: i64) -> Result<()> {
        loop {
            let Some(i) = (0..self.evict.len())
                .filter_map(|i| self.evict[i].1.timed.map(|(_, _, next)| (next, i)))
                .filter(|(next, _)| *next <= upto)
                .min()
                .map(|(_, i)| i)
            else {
                return Ok(());
            };
            let (w, e) = &mut self.evict[i];
            let w = *w;
            let (rule, every, at) = e.timed.expect("a tick is a timed cache's");
            e.timed = Some((rule, every, at.checked_add(every).ok_or_else(|| anyhow!("a planned time past 2^63-1 ns"))?));
            let mut g = self.shared.lock().unwrap();
            let name = g.name;
            let mut t = g.tiers.get_mut(&w).expect("a timed cache is declared");
            let state = [t.used, t.entries.len() as i64];
            let ev = self.eval.as_mut().expect("a timeline with a timed cache has its evaluator");
            ev.tier_state = Some((w.0, state));
            let r = (|| -> ER<(bool, i64)> { Ok((ev.expr(&rule.when)?.as_bool()?, ev.expr(&rule.count)?.as_int()?)) })();
            ev.tier_state = None;
            let (go, count) = r.map_err(|e| match e {
                EvalError::Other(e) => e.context(format!("timeline `{}`: cache `{}`: its `evict` at {at} ns", name, w.0)),
                EvalError::BelowFrom => anyhow!("timeline `{}`: cache `{}`: its `evict` at {at} ns", name, w.0),
                EvalError::Deep => unreachable!("the outermost `at` evaluates what a nested one put off"),
            })?;
            if !go || count <= 0 {
                continue;
            }
            let mut gone = Vec::new();
            let mut unmade = Vec::new();
            while (gone.len() as i64) < count {
                let Some((o, k)) = t.victims.pop_first() else { break };
                if self.fed {
                    // a chunk whose store has not ended is no victim, and the next in order goes
                    let stored = t.entries[&k].stored;
                    drop(g);
                    let passed = self.unmade(i, k, stored);
                    g = self.shared.lock().unwrap();
                    t = g.tiers.get_mut(&w).expect("a timed cache is declared");
                    if passed {
                        unmade.push((o, k));
                        continue;
                    }
                }
                let v = t.entries.remove(&k).expect("a victim is held in the cache");
                t.used -= v.size;
                t.unheld -= v.size;
                if t.keep {
                    t.aside.insert(k, v);
                }
                gone.push(k);
            }
            t.victims.extend(unmade);
            let body = t.on_evict;
            drop(g);
            if body && !gone.is_empty() {
                self.spawn_evictions(w, at, gone, None);
            }
        }
    }
}

/// What a lane's step gave the timeline's driver.
enum TlOut<'a> {
    Op,
    Control(Control<'a>),
}

/// What a timeline's step gave: a lane's event, its end, or, under run order, nothing yet
/// (`TlRun::waiting` says what it waits for).
enum TlStep<'a> {
    Out(usize, TlOut<'a>),
    End,
    Wait,
}

/// A `let` that a `prev` reads: its value in the latest iteration evaluated and in the one
/// before, by loop index, under the outer indices they were evaluated at.
#[derive(Clone)]
struct PrevSlot<'a> {
    outer: Vec<i64>,
    cur: (i64, Value<'a>),
    prev: Option<(i64, Value<'a>)>,
}

pub struct Vm<'m, 'a> {
    pub model: &'m Model<'a>,
    template: &'a str,
    actor: i64,
    actor_count: i64,
    frames: Vec<Frame<'a>>,
    scopes: Vec<ScopeLevel<'a>>,
    shifts: Vec<Shift<'a>>,
    /// Values of `x @ i` already evaluated, by definition, index, and the indices of the
    /// enclosing loops. `x @ i` is a pure function of those (and of this actor), so this
    /// stores nothing the definition does not say; it makes a chain that steps back one
    /// index per iteration (`x @ k-1`) one link per iteration instead of a walk to the
    /// start, and keeps the recursion as deep as one link, not as the loop is long.
    /// In a cell because the driver of a fork takes its `snapshot`, which shares it, from a
    /// walk it only reads.
    at_cache: std::cell::RefCell<AtCache<'a>>,
    /// The stack address the outermost `x @ i` being evaluated stands at, and the link put off
    /// under it (`EvalError::Deep`).
    at_base: usize,
    at_put_off: Option<AtLink<'a>>,
    /// Frames visible to the expression being evaluated (shorter during a shifted evaluation).
    depth: usize,
    fields: Option<Fields<'a>>,
    open: HashMap<Arc<str>, FileState>,
    written: HashMap<Arc<str>, Own<'a>>,
    /// How many of `written` were marked `gone` since those were last let go.
    gone: usize,
    phases: Vec<Arc<str>>,
    indices_buf: Vec<i64>,
    /// The sub-actor body of a resumed VM.
    sub_body: Option<&'a [Node]>,
    /// Unit lengths of recently addressed container files (`GRAMMAR_OPTIONS.md` §6.3: the
    /// layout is computed once per open file and held). Bounded; never shared.
    unit_lens: HashMap<(usize, i64), Arc<Vec<i64>>>,
    /// Sizes and sample offsets of the container files this actor addressed last, most recent
    /// last (`DsMeta::file_geom`): a file's samples' sizes are drawn once while it is read, not
    /// once per op. Bounded by `GEOM_FILES` files and `GEOM_OFFSETS` offset anchors, never a
    /// table over the dataset; never shared.
    geom: Vec<((usize, i64), Arc<FileGeom>)>,
    stack: Vec<Cont<'a>>,
    pending: Pending<'a>,
    pending_fork: Option<PendingFork<'a>>,
    /// In a lane of a timeline: what the timeline's lanes have published, and this lane's
    /// planned clock in nanoseconds.
    tl: Option<Arc<Mutex<TlShared<'a>>>>,
    /// A lane of a timeline `keyed` by its lanes (contract 0.31): its draws, and its `demand`s'
    /// hashes, with the actor instance left out. The number of scopes around the timeline: a
    /// definition of one of those, which `x @ i` evaluates again, draws with the actor's key as
    /// it did where it stands (`at_eval`).
    lane_keys: Option<usize>,
    clock: i64,
    /// In a namespace's `content` being made, the word's index (contract 0.41, V48).
    word: i64,
    /// Each content namespace's words as this instance has made them, by namespace index
    /// (contract 0.41, V48): grown to the longest write, made once.
    contents: HashMap<usize, (Option<Arc<[i64]>>, Arc<[u8]>)>,
    /// This lane's demand clock (contract 0.37): `clock` with every op and wait taking none and
    /// a `compute`'s `recompute` none.
    dclock: i64,
    /// The demand part of the `compute` given last (contract 0.37), which a timeline's driver
    /// moves the demand clock by.
    compute_demand: i64,
    /// The measured groups this lane is in, innermost last: their measure and their start on
    /// the planned and the demand clock (contract 0.37).
    gstack: Vec<(&'a str, i64, i64, Option<(i64, bool)>)>,
    /// A keyed measured group's open instance on this lane (contract 0.39), by measure and key:
    /// its first start on the planned and the demand clock, and whether that start is judged.
    keyed: HashMap<(&'a str, i64), (i64, i64, bool)>,
    /// A timeline this walk has entered and not finished.
    tlrun: Option<Box<TlRun<'m, 'a>>>,
    /// Who feeds its timelines of run order (contract 0.30), and the clock no lane of one is
    /// stepped past (`set_bound`).
    order_src: OrderSrc,
    bound: i64,
    /// The demand of the timelines this walk has finished (`demand`).
    demand: (u64, u64),
    /// The measured groups of the timelines this walk has finished (`TlShared::groups`).
    groups: BTreeMap<String, Vec<(i64, i64)>>,
    /// The tally of the timelines this walk has finished (`Tally`).
    tally: Tally,
    /// The values of the `let`s a `prev` reads, by definition.
    /// Shared with the bodies the lane submits until one of them changes it.
    prev_slots: Arc<HashMap<usize, PrevSlot<'a>>>,
    /// The chunk keys of the sequences this walk asked of last, by sequence and `per`.
    key_memo: Vec<(Arc<Seq>, i64, Arc<Vec<u64>>)>,
    /// While a tier's `order` is computed: the entry's values `cached` reads.
    cached: Option<[i64; 6]>,
    /// While a timed cache's `when` and `count` are computed: the cache, and what `used` and
    /// `entries` read of it at the tick (contract 0.19; by those names since 0.29).
    tier_state: Option<(&'a str, [i64; 2])>,
    /// In an eviction lane: its victim's key, which `victim` reads (contract 0.19), and the
    /// member it was evicted from, which `member` reads (contract 0.31).
    victim: Option<i64>,
    victim_member: i64,
    /// Where its timelines note what they do to their lanes (`note_lanes`).
    notes: Option<Notes>,
    /// What this lane holds, by name (contract 0.18).
    holds: Vec<(&'a str, Hold<'a>)>,
    /// This lane's index in its timeline.
    lane: usize,
    /// On a worker lane of an `answered` body (contract 0.34), and handed from an `answered` to
    /// the body it submits next.
    answer: Option<AnswerSlot>,
    pending_answer: Option<AnswerSlot>,
    /// The paths whose `open` answered an error (contract 0.34): the ops on their handles are
    /// not issued, a `close` included.
    failed: std::collections::HashSet<Arc<str>>,
    /// An `answer` whose op was issued and whose answer has not come (contract 0.34).
    branch: Option<Branch<'a>>,
    /// On an eviction lane of a cache that keeps a victim (contract 0.34).
    keep: Option<KeepSlot<'a>>,
    /// Loops go through their first iteration alone (`first_iterations`).
    once: bool,
}

/// The bounds of a VM's file geometry cache (`Vm::geom`): the files an actor interleaves
/// (a `cycle` of shards, the files of a batch), and 8 MiB of sample offsets. A file of more
/// samples than `GEOM_OFFSETS` holds an anchor every k = ceil(n / `GEOM_OFFSETS`) samples or
/// so, and an offset draws at most k-1 sizes from its anchor (`DsMeta::offset_from_geom`).
const GEOM_FILES: usize = 16;
const GEOM_OFFSETS: usize = 1 << 20;

/// The offset anchors `geom` holds.
fn geom_held(geom: &[((usize, i64), Arc<FileGeom>)]) -> usize {
    geom.iter().map(|(_, g)| g.anchors.as_ref().map_or(0, |o| o.len())).sum()
}

impl<'m, 'a: 'm> Vm<'m, 'a> {
    pub fn new(model: &'m Model<'a>, template: &'a str, actor: i64, actor_count: i64) -> Self {
        Vm {
            model,
            template,
            actor,
            actor_count,
            frames: Vec::new(),
            scopes: vec![ScopeLevel { bindings: HashMap::default(), arrays: HashMap::default(), body: &[], depth: 0 }],
            shifts: Vec::new(),
            at_cache: Default::default(),
            at_base: 0,
            at_put_off: None,
            depth: 0,
            fields: None,
            open: HashMap::default(),
            written: HashMap::default(),
            gone: 0,
            phases: Vec::new(),
            indices_buf: Vec::new(),
            unit_lens: HashMap::default(),
            geom: Vec::new(),
            sub_body: None,
            stack: Vec::new(),
            pending: Pending::empty(),
            pending_fork: None,
            tl: None,
            lane_keys: None,
            clock: 0,
            word: 0,
            contents: HashMap::default(),
            dclock: 0,
            compute_demand: 0,
            gstack: Vec::new(),
            keyed: HashMap::default(),
            tlrun: None,
            order_src: OrderSrc::None,
            bound: i64::MAX,
            demand: (0, 0),
            groups: BTreeMap::new(),
            tally: Tally::default(),
            prev_slots: Arc::default(),
            key_memo: Vec::new(),
            cached: None,
            tier_state: None,
            victim: None,
            victim_member: 0,
            notes: None,
            holds: Vec::new(),
            lane: 0,
            answer: None,
            pending_answer: None,
            failed: Default::default(),
            branch: None,
            keep: None,
            once: false,
        }
    }

    /// From here on every loop goes through its first iteration alone, if it has one: a look at
    /// what a body does, never its walk.
    pub(crate) fn first_iterations(&mut self) {
        self.once = true;
    }

    /// A sub-actor VM: the parent's state at the fork. `start_sub` begins one sub-actor.
    pub fn resume(snap: Snapshot<'m, 'a>) -> Self {
        let depth = snap.frames.len();
        Vm {
            model: snap.model,
            template: snap.template,
            actor: snap.actor,
            actor_count: snap.actor_count,
            frames: snap.frames,
            scopes: snap.scopes,
            shifts: Vec::new(),
            at_cache: snap.at_cache.into(),
            at_base: 0,
            at_put_off: None,
            depth,
            fields: None,
            open: snap.open,
            gone: snap.written.values().filter(|w| w.gone).count(),
            written: snap.written,
            phases: snap.phases,
            indices_buf: Vec::new(),
            unit_lens: HashMap::default(),
            geom: Vec::new(),
            sub_body: Some(snap.body),
            stack: Vec::new(),
            pending: Pending::empty(),
            pending_fork: None,
            tl: None,
            lane_keys: None,
            clock: 0,
            word: 0,
            contents: HashMap::default(),
            dclock: 0,
            compute_demand: 0,
            gstack: Vec::new(),
            keyed: HashMap::default(),
            tlrun: None,
            order_src: OrderSrc::None,
            bound: i64::MAX,
            demand: (0, 0),
            groups: BTreeMap::new(),
            tally: Tally::default(),
            prev_slots: Arc::default(),
            key_memo: Vec::new(),
            cached: None,
            tier_state: None,
            victim: None,
            victim_member: 0,
            notes: None,
            holds: Vec::new(),
            lane: 0,
            answer: None,
            pending_answer: None,
            failed: Default::default(),
            branch: None,
            keep: None,
            once: false,
        }
    }

    /// `resume` into a VM that has already run a sub-actor: the same state, with this VM's
    /// allocations kept (a pool thread resumes once per fork, `run.rs`).
    pub fn resume_from(&mut self, snap: &Snapshot<'m, 'a>) {
        self.model = snap.model;
        self.template = snap.template;
        self.actor = snap.actor;
        self.actor_count = snap.actor_count;
        self.frames.clone_from(&snap.frames);
        self.scopes.truncate(snap.scopes.len());
        for (i, s) in snap.scopes.iter().enumerate() {
            match self.scopes.get_mut(i) {
                Some(mine) => {
                    mine.bindings.clone_from(&s.bindings);
                    mine.arrays.clone_from(&s.arrays);
                    mine.body = s.body;
                    mine.depth = s.depth;
                }
                None => self.scopes.push(s.clone()),
            }
        }
        self.shifts.clear();
        self.at_cache.get_mut().clone_from(&snap.at_cache);
        self.depth = snap.frames.len();
        self.fields = None;
        self.open.clone_from(&snap.open);
        self.written.clone_from(&snap.written);
        self.gone = self.written.values().filter(|w| w.gone).count();
        self.phases.clone_from(&snap.phases);
        self.indices_buf.clear();
        self.unit_lens.clear();
        self.geom.clear();
        self.sub_body = Some(snap.body);
        self.stack.clear();
        self.pending = Pending::empty();
        self.pending_fork = None;
        self.tl = None;
        self.clock = 0;
        self.dclock = 0;
        self.gstack.clear();
        self.keyed.clear();
        self.tlrun = None;
        self.prev_slots = Arc::default();
        self.key_memo.clear();
        self.victim = None;
    }

    #[allow(clippy::too_many_arguments)]
    fn snapshot_of(model: &'m Model<'a>, template: &'a str, actor: i64, actor_count: i64, frames: &[Frame<'a>], scopes: &[ScopeLevel<'a>], phases: &[Arc<str>], open: &HashMap<Arc<str>, FileState>, written: &HashMap<Arc<str>, Own<'a>>, at_cache: AtCache<'a>, body: &'a [Node]) -> Snapshot<'m, 'a> {
        Snapshot {
            model,
            template,
            actor,
            actor_count,
            frames: frames.to_vec(),
            scopes: scopes.to_vec(),
            phases: phases.to_vec(),
            open: open.clone(),
            written: written.clone(),
            at_cache,
            body,
        }
    }

    /// Begin walking an actor instance's body; `next` then yields its events.
    pub fn start(&mut self, body: &'a [Node]) {
        self.push_body(body);
    }

    /// On a resumed VM: begin the sub-actor body at index `k` of the fork (ordinal, so the
    /// frame's index is `from + k·step`). Call once the previous sub-actor's walk has ended.
    pub fn start_sub(&mut self, k: i64) {
        let body = self.sub_body.expect("start_sub on a VM that was not resumed from a snapshot");
        let f = self.frames.last_mut().expect("a resumed VM has the fork frame");
        // wrapping is exact: the index fits (it is below the loop's `to`), only k·step may not
        f.idx = f.from.wrapping_add(k.wrapping_mul(f.step));
        self.push_body(body);
    }

    /// The next event, or `None` when the body started by `start` / `start_sub` has ended.
    /// Between two calls the VM holds no borrowed state, so a driver may hold the walk at any
    /// event for as long as it likes (an outstanding I/O, a channel, a barrier, a timer).
    pub fn next(&mut self) -> Result<Option<Event<'_, 'a>>> {
        Ok(self.next_at()?.map(|(e, _)| e))
    }

    /// `next`, with where in a timeline the event came from: its lane's executor lane and
    /// planned time (after a `compute`, the time it ends at); `None` outside a timeline.
    pub fn next_at(&mut self) -> Result<Option<(Event<'_, 'a>, Option<TlAt>)>> {
        loop {
            if self.tlrun.is_some() {
                match self.tl_step()? {
                    TlStep::Wait => return Ok(None),
                    TlStep::Out(l, out) => {
                        let fed = matches!(self.order_src, OrderSrc::Run);
                        let tl = self.tlrun.as_ref().unwrap();
                        let lane = tl.lanes[l].vm.as_ref().unwrap();
                        let at = Some(TlAt { exec: tl.lanes[l].exec, plan: lane.clock, lane: l, fed: fed && tl.fed && lane.clock >= 0 });
                        {
                            // the caches' fill as the walk first issues an op planned at or past W
                            let mut g = tl.shared.lock().unwrap();
                            if let (false, Some((w, _))) = (g.w_taken, g.judged) {
                                if lane.clock >= w && matches!(out, TlOut::Op) {
                                    g.w_taken = true;
                                    g.tally.at_w = g.fills();
                                }
                            }
                        }
                        return Ok(Some((match out {
                            TlOut::Op => {
                                let (op, ctx) = lane.current();
                                Event::Op(op, ctx)
                            }
                            TlOut::Control(c) => Event::Control(c, lane.ctx()),
                        }, at)));
                    }
                    TlStep::End => {
                        if let Some(r) = self.tlrun.take() {
                            let mut g = r.shared.lock().unwrap();
                            let d = g.demand;
                            self.demand = (self.demand.0.wrapping_add(d.0), self.demand.1 + d.1);
                            g.tally.at_end = g.fills();
                            self.tally.add(&g.tally);
                            for (k, v) in std::mem::take(&mut g.groups) {
                                self.groups.entry(k).or_default().extend(v);
                            }
                        }
                    }
                }
            }
            let n = match self.step() {
                Ok(n) => n,
                Err(e) => return Err(self.wrap(e)),
            };
            return Ok(match n {
                None => None,
                Some(Next::Timeline) => continue,
                Some(Next::Op) => {
                    let (op, ctx) = self.current();
                    Some((Event::Op(op, ctx), None))
                }
                Some(Next::Control(c)) => Some((Event::Control(c, self.ctx()), None)),
                Some(Next::Fork(k)) => Some((Event::Fork(k), None)),
                Some(Next::Trace(t)) => Some((Event::Trace(t, self.ctx()), None)),
                Some(Next::Block) => return Err(anyhow!("a lane waited outside a timeline (V34)")),
                Some(Next::Submit(..)) => unreachable!("a `submit` outside a timeline is refused when walked"),
                Some(Next::AnswerWait) => unreachable!("an `answered` outside a timeline is refused when walked"),
                Some(Next::SpanBegin(name, _, _)) => Some((Event::Span(Some(name)), None)),
                Some(Next::SpanEnd) => Some((Event::Span(None), None)),
            });
        }
    }

    /// A lane's next event, for `tl_step`: `next` without the timeline (a lane holds none, V30)
    /// and with `Block`.
    fn lane_next(&mut self) -> Result<LaneEv<'a>> {
        let n = match self.step() {
            Ok(n) => n,
            Err(e) => return Err(self.wrap(e)),
        };
        Ok(match n {
            None => LaneEv::End,
            Some(Next::Op) => LaneEv::Op,
            Some(Next::Control(c)) => LaneEv::Ctl(c),
            Some(Next::Fork(k)) => LaneEv::Fork(k),
            Some(Next::Trace(_)) => LaneEv::Trace,
            Some(Next::Block) => LaneEv::Block,
            Some(Next::Submit(w, j, b)) => LaneEv::Submit(w, j, b),
            Some(Next::SpanBegin(n, w, k)) => LaneEv::SpanBegin(n, w, k),
            Some(Next::SpanEnd) => LaneEv::SpanEnd,
            Some(Next::AnswerWait) => LaneEv::AnswerWait,
            Some(Next::Timeline) => unreachable!("a timeline inside a timeline is refused when entered"),
        })
    }

    /// A timeline's next event: the lane planned soonest steps until it issues an op or a
    /// `compute` (which moves its clock and puts it back), forks (its sub-actors become lanes
    /// at its clock; a joined fork holds it until they end), or ends. `None` when every lane
    /// has ended.
    fn tl_step(&mut self) -> Result<TlStep<'a>> {
        type S<'a> = LaneEv<'a>;
        let bound = self.bound;
        let run = self.tlrun.as_mut().unwrap();
        run.waiting = None;
        // the op given last: a log feeds it here, in planned order; a run that has not fed
        // it has it in flight
        if let Some(l) = run.await_feed {
            match &mut self.order_src {
                OrderSrc::Log(next) => {
                    let f = next()?;
                    let at = run.lanes[l].vm.as_ref().map_or(0, |v| v.clock).saturating_add(f.delta.max(0));
                    run.feed(l, at, f.answer.as_deref())?;
                }
                _ => {
                    run.await_feed = None;
                    run.lanes[l].flight = true;
                    run.flights += 1;
                    run.cur = None;
                }
            }
        }
        loop {
            let cur = match run.cur {
                Some(c) => c,
                None => match {
                    if run.fed && (run.flights > 0 || !run.heap.is_empty()) {
                        // a tick is due at its own time, not at the next lane's step: those
                        // up to the bound, and no later than the lane next to step
                        let top = run.heap.peek().map_or(i64::MAX, |Reverse((t, ..))| *t);
                        let upto = top.min(bound);
                        if let Some(at) = run.next_tick().filter(|at| *at <= upto && upto < i64::MAX) {
                            run.w = run.w.max(at);
                            run.ticks(at)?;
                            continue;
                        }
                        if top > bound || run.heap.is_empty() {
                            let next = [run.heap.peek().map(|Reverse((t, ..))| *t), run.next_tick()].into_iter().flatten().min();
                            run.waiting = Some(next);
                            return Ok(TlStep::Wait);
                        }
                    }
                    if let Some(Reverse((t, ..))) = run.heap.peek() {
                        let t = *t;
                        run.ticks(t)?;
                    }
                    run.heap.pop()
                } {
                    Some(Reverse((t, _, _, _, l))) => {
                        run.w = run.w.max(t);
                        run.cur = Some(l);
                        l
                    }
                    None => {
                        let g = run.shared.lock().unwrap();
                        if let Some(((c, t, _), _)) = g.waiters.iter().filter(|(_, q)| !q.is_empty()).min_by_key(|(w, _)| **w) {
                            let what = if c.is_empty() { format!("resource `{t}`") } else { format!("cache `{c}`") };
                            bail!("timeline `{}`: lanes wait on {what}, and no lane that could release it is left (V34)", g.name);
                        }
                        // a lane not ended and in no queue would be dropped: never a walk's end
                        if let Some((l, x)) = run.lanes.iter().enumerate().find(|(_, x)| x.vm.is_some()) {
                            bail!("timeline `{}`: lane {l} has not ended and nothing will step it (waiting on {} bodies, {} sub-actors, parked {}, in flight {})",
                                  g.name, x.bodies.iter().map(|b| b.0).sum::<usize>(), x.wait, x.parked, x.flight);
                        }
                        return Ok(TlStep::End);
                    }
                },
            };
            let vm = run.lanes[cur].vm.as_mut().unwrap();
            // a lane that waited for another's names stands at its op still
            let s = if run.names.stalled.remove(&cur) { S::Op } else { vm.lane_next()? };
            {
                // a release or a waiter gone through gave room: its first waiter tries again
                let mut g = run.shared.lock().unwrap();
                let wake = std::mem::take(&mut g.wake);
                for (w, t) in wake {
                    if let Some(&l) = g.waiters.get(&w).and_then(|q| q.front()) {
                        let lane = &mut run.lanes[l];
                        if lane.parked {
                            lane.parked = false;
                            let v = lane.vm.as_mut().unwrap();
                            v.clock = v.clock.max(t);
                            run.seq += 1;
                            run.heap.push(Reverse((v.clock, lane.class, lane.key.clone(), run.seq, l)));
                        }
                    }
                }
                let evicted = std::mem::take(&mut g.evicted);
                drop(g);
                let by = run.lanes[cur].exec;
                for (w, at, keys) in evicted {
                    run.spawn_evictions(w, at, keys, Some(by));
                }
            }
            match s {
                S::Block => {
                    run.lanes[cur].parked = true;
                    run.cur = None;
                }
                S::Op => {
                    // an op planned before zero is the history's: done at its planned time,
                    // as a walk nobody feeds does it, never issued nor fed nor logged
                    let history = run.lanes[cur].vm.as_ref().unwrap().clock < 0;
                    if run.fed && !history {
                        if let Some(on) = run.awaits(cur) {
                            run.names.stalled.insert(cur);
                            run.names.waits.entry(on).or_default().push(cur);
                            run.cur = None;
                            continue;
                        }
                        run.await_feed = Some(cur);
                    } else {
                        // nobody feeds the walk: the plan answers (contract 0.34)
                        let vm = run.lanes[cur].vm.as_mut().unwrap();
                        let a = vm.planned_answer();
                        vm.apply_answer(a.as_deref())?;
                    }
                    return Ok(TlStep::Out(cur, TlOut::Op));
                }
                S::Ctl(Control::Compute { ns }) => {
                    let vm = run.lanes[cur].vm.as_mut().unwrap();
                    if ns < 0 || vm.compute_demand < 0 {
                        return Err(vm.wrap(EvalError::Other(anyhow!("compute {ns}: a negative time in a timeline"))));
                    }
                    if vm.clock >= 0 && ns > vm.compute_demand {
                        let mut g = run.shared.lock().unwrap();
                        g.tally.recompute_ns = g.tally.recompute_ns.saturating_add(ns - vm.compute_demand);
                        g.tally.recomputes += 1;
                    }
                    vm.clock = vm.clock.checked_add(ns).ok_or_else(|| anyhow!("a planned time past 2^63-1 ns"))?;
                    // its demand part alone on the demand clock (contract 0.37)
                    vm.dclock = vm.dclock.saturating_add(vm.compute_demand);
                    run.cur = None;
                    run.ready(cur);
                    return Ok(TlStep::Out(cur, TlOut::Control(Control::Compute { ns })));
                }
                S::Ctl(c) => {
                    let what = match c {
                        Control::Barrier { .. } => "barrier",
                        Control::Put { .. } => "put",
                        Control::Take { .. } => "take",
                        Control::Channel { .. } => "channel",
                        Control::Hook { .. } => "hook",
                        Control::Emit { .. } => "emit",
                        Control::Compute { .. } => unreachable!(),
                    };
                    let vm = run.lanes[cur].vm.as_ref().unwrap();
                    return Err(vm.wrap(EvalError::Other(anyhow!("a `{what}` inside a timeline: its lanes are planned, never waiting on one another but by a joined `parallel` (V30)"))));
                }
                S::Trace | S::Fork(ForkKind::Loader { .. }) => {
                    let what = if matches!(s, LaneEv::Trace) { "trace" } else { "loader" };
                    let vm = run.lanes[cur].vm.as_ref().unwrap();
                    return Err(vm.wrap(EvalError::Other(anyhow!("a `{what}` inside a timeline: its lanes are planned, never waiting on one another but by a joined `parallel` (V30)"))));
                }
                S::Fork(ForkKind::Parallel { width, .. }) => {
                    let lane = &mut run.lanes[cur];
                    let vm = lane.vm.as_mut().unwrap();
                    let join = vm.pending_fork.as_ref().map_or(true, |f| f.join);
                    let mut snap = vm.snapshot();
                    lane_files(&mut snap.open, OpenedBy::Lane);
                    vm.accept_fork();
                    let (clock, dclock) = (vm.clock, vm.dclock);
                    let mut key = lane.key.clone();
                    key.push(lane.forks);
                    lane.forks += 1;
                    let parent = lane.exec;
                    if let Some(n) = &run.notes {
                        let first = run.lanes.len() as i64;
                        n.lock().unwrap().push(TlNote::Fork { parent, kids: (0..width.max(0)).map(|k| (1, first + k, 0)).collect(), join, plan: clock });
                    }
                    for k in 0..width {
                        let mut kid = Vm::resume(snap.clone());
                        kid.tl = Some(run.shared.clone());
                        kid.lane_keys = run.lane_keys;
                        kid.clock = clock;
                        kid.dclock = dclock;
                        kid.gstack.clear();
                        kid.keyed.clear();
                        kid.lane = run.lanes.len();
                        kid.start_sub(k);
                        let mut kkey = key.clone();
                        kkey.push(k);
                        let exec = (1, run.lanes.len() as i64, 0);
                        run.lanes.push(Lane { vm: Some(Box::new(kid)), key: kkey, parent: join.then_some(cur), forks: 0, wait: 0, until: 0, duntil: 0, parked: false, flight: false, span_parent: None, bodies: Vec::new(), span_wait: false, class: 1, exec, joined: None, ended: None });
                        let l = run.lanes.len() - 1;
                        run.ready(l);
                    }
                    // a parent goes on before its sub-actors, which have its clock and longer keys
                    if join && width > 0 {
                        run.lanes[cur].wait = width;
                        run.lanes[cur].until = clock;
                        run.lanes[cur].duntil = dclock;
                        run.cur = None;
                    }
                }
                S::Submit(name, join, body) => {
                    let Some(wi) = run.workers.iter().position(|w| w.0 == name) else {
                        let g = run.shared.lock().unwrap();
                        let vm = run.lanes[cur].vm.as_ref().unwrap();
                        return Err(vm.wrap(EvalError::Other(anyhow!("submit: timeline `{}` declares no workers `{name}` (V36)", g.name))));
                    };
                    // its key is its submission: at one instant the worker lanes go in the order
                    // submitted, and its worker lane is the ordinal mod `lanes`
                    let ord = run.workers[wi].3;
                    run.workers[wi].3 += 1;
                    let slot = run.lanes[cur].vm.as_mut().unwrap().pending_answer.take();
                    let vm = run.lanes[cur].vm.as_ref().unwrap();
                    // the lane's frames as they stand: the body's ops carry the indices they would inline
                    let mut snap = Self::snapshot_of(vm.model, vm.template, vm.actor, vm.actor_count, &vm.frames, &vm.scopes, &vm.phases, &vm.open, &vm.written, vm.at_shared(), body);
                    lane_files(&mut snap.open, OpenedBy::Lane);
                    let (clock, dclock, prevs) = (vm.clock, vm.dclock, vm.prev_slots.clone());
                    // the chunk keys the lane holds: a pure cache, given so a body a key does not
                    // hash its sequence again (an `answered` submits one a key, 2026-12-02)
                    let memo = vm.key_memo.clone();
                    let from = run.fed.then(|| BodyFrom::Submitted(Box::new(Submitted { body, frames: vm.frames.len(), scopes: vm.scopes.len(), phases: vm.phases.len(), open: snap.open.clone(), written: vm.written.clone(), prevs: prevs.clone() })));
                    let mut kid = Vm::resume(snap);
                    kid.key_memo = memo;
                    kid.tl = Some(run.shared.clone());
                    kid.lane_keys = run.lane_keys;
                    kid.clock = clock;
                    kid.dclock = dclock;
                    kid.lane = run.lanes.len();
                    // and the values a `prev` reads, as the lane holds them here
                    kid.prev_slots = prevs;
                    kid.answer = slot;
                    kid.start(body);
                    let exec = (2, wi as i64, ord % run.workers[wi].1);
                    if let Some(n) = &run.notes {
                        n.lock().unwrap().push(TlNote::Submit { parent: run.lanes[cur].exec, worker: exec, workers: wi, name: Arc::from(name), staging: run.workers[wi].2, join, plan: clock });
                    }
                    let joined = join.then_some(run.lanes[cur].exec);
                    run.lanes.push(Lane { vm: Some(Box::new(kid)), key: vec![wi as i64, ord], parent: None, forks: 0, wait: 0, until: 0, duntil: 0, parked: false, flight: false, span_parent: None, bodies: Vec::new(), span_wait: false, class: 2, exec, joined, ended: None });
                    let l = run.lanes.len() - 1;
                    if join {
                        // V36 holds that it is in a span
                        let depth = run.lanes[cur].bodies.len() - 1;
                        run.lanes[l].span_parent = Some((cur, depth));
                        run.lanes[cur].bodies[depth].0 += 1;
                    }
                    if let Some(from) = from {
                        run.unended(l, from);
                    }
                    run.begin(l);
                }
                S::SpanBegin(name, staging, keyed) => {
                    run.lanes[cur].bodies.push((0, i64::MIN));
                    let judged = {
                        let v = run.lanes[cur].vm.as_mut().unwrap();
                        v.gstack.push((name, v.clock, v.dclock, keyed));
                        let g = run.shared.lock().unwrap();
                        let now = g.judged.map_or(true, |(a, b)| (a..=b).contains(&v.dclock));
                        // a keyed group's instances are one, judged by the first's start (contract 0.39)
                        match keyed {
                            Some((k, _)) => v.keyed.entry((name, k)).or_insert((v.clock, v.dclock, now)).2,
                            None => now,
                        }
                    };
                    if let Some(n) = &run.notes {
                        let lane = &run.lanes[cur];
                        // V36 holds that it names one of the timeline's workers
                        let staging = staging.and_then(|w| run.workers.iter().position(|x| x.0 == w).map(|i| (i, Arc::from(w), run.workers[i].2)));
                        n.lock().unwrap().push(TlNote::SpanBegin { lane: lane.exec, name: Arc::from(name), staging, plan: lane.vm.as_ref().unwrap().clock, judged, key: keyed });
                    }
                }
                S::AnswerWait => {
                    // an `answered` binds once its bodies have ended (contract 0.34): the lane
                    // waits for the bodies its span joined so far, as at the span's end
                    if run.lanes[cur].bodies.last().is_some_and(|b| b.0 > 0) {
                        run.lanes[cur].span_wait = true;
                        run.cur = None;
                    }
                }
                S::SpanEnd => {
                    // for the bodies it joined itself; an enclosing span's are its own to wait for
                    let waits = run.lanes[cur].bodies.last().is_some_and(|b| b.0 > 0);
                    let demand = {
                        let v = run.lanes[cur].vm.as_mut().unwrap();
                        let (m, c, d, keyed) = v.gstack.pop().expect("a span's end follows its begin");
                        let mut g = run.shared.lock().unwrap();
                        // a keyed group (contract 0.39): its instances one, counted when one closes it,
                        // from the first's start; its D on the demand clock over the whole
                        let (c, d, judged) = match keyed {
                            None => (c, d, g.judged.map_or(true, |(a, b)| (a..=b).contains(&d))),
                            Some((k, true)) => v.keyed.remove(&(m, k)).expect("a keyed group's first instance began it"),
                            Some((_, false)) => (c, d, false),
                        };
                        let demand = v.dclock - d;
                        if judged && waits {
                            run.lanes[cur].ended = Some((m, c, d));
                        } else if judged {
                            v.judged_instance(&mut g, m, c, d);
                        }
                        demand
                    };
                    if let Some(n) = &run.notes {
                        let lane = &run.lanes[cur];
                        n.lock().unwrap().push(TlNote::SpanEnd { lane: lane.exec, plan: lane.vm.as_ref().unwrap().clock, demand });
                    }
                    // the lane goes on when the bodies its span joined have ended, as the run
                    // does; under planned order too (2026-11-29), or an op the lane plans next on
                    // a path a body writes is planned before the write
                    if waits {
                        run.lanes[cur].span_wait = true;
                        run.cur = None;
                    } else {
                        run.lanes[cur].bodies.pop();
                    }
                }
                S::End => {
                    let lane = &mut run.lanes[cur];
                    if let Some((h, _)) = lane.vm.as_ref().and_then(|v| v.holds.first()) {
                        let g = run.shared.lock().unwrap();
                        bail!("timeline `{}`: a lane ended holding `{h}`, which only its own `release` gives back (V34)", g.name);
                    }
                    // a keyed group nothing closed (contract 0.39): not counted, its judged ones reported
                    if let Some(v) = lane.vm.as_ref().filter(|v| !v.keyed.is_empty()) {
                        let mut g = run.shared.lock().unwrap();
                        for ((m, _), (_, _, judged)) in &v.keyed {
                            if *judged {
                                *g.tally.open.entry(m.to_string()).or_default() += 1;
                            }
                        }
                    }
                    if let Some(v) = lane.vm.as_ref() {
                        if let Some(a) = &v.answer {
                            a.results.lock().unwrap().push((a.value, a.ok));
                        }
                        if let Some(k) = &v.keep {
                            // its victim back in its place when a `keep` ran
                            let victim = v.victim.expect("an eviction lane has its victim");
                            let mut g = run.shared.lock().unwrap();
                            let t = g.tiers.get_mut(&k.w).expect("a keeping cache is declared");
                            if let Some(e) = t.aside.remove(&victim) {
                                if k.kept && !t.entries.contains_key(&victim) {
                                    t.used = t.used.checked_add(e.size).ok_or_else(|| anyhow!("keep: cache `{}` holds more than 2^63-1 bytes", k.w.0))?;
                                    if e.holds == 0 {
                                        if let Some(o) = &e.ord {
                                            t.victims.insert(o.clone(), victim);
                                            t.unheld += e.size;
                                        }
                                    }
                                    t.entries.insert(victim, e);
                                }
                            }
                        }
                    }
                    let (end, dend) = lane.vm.take().map_or((0, 0), |v| (v.clock, v.dclock));
                    {
                        let mut g = run.shared.lock().unwrap();
                        g.tally.last_end = g.tally.last_end.max(end);
                    }
                    if lane.class == 1 {
                        if let Some(n) = &run.notes {
                            n.lock().unwrap().push(TlNote::End { lane: lane.exec, plan: end });
                        }
                    }
                    if let (2, Some(n)) = (lane.class, &run.notes) {
                        n.lock().unwrap().push(TlNote::BodyEnd { parent: lane.joined, worker: lane.exec, plan: end });
                    }
                    run.cur = None;
                    let (parent, exec, span_parent) = (lane.parent, lane.exec, lane.span_parent);
                    run.named(cur, end);
                    if let Some((p, depth)) = span_parent {
                        let waits = &mut run.lanes[p];
                        let b = &mut waits.bodies[depth];
                        *b = (b.0 - 1, b.1.max(end));
                        let (left, until) = *b;
                        if left == 0 && waits.span_wait && depth + 1 == waits.bodies.len() {
                            waits.span_wait = false;
                            let v = waits.vm.as_mut().expect("a lane waiting for its span's bodies has not ended");
                            v.clock = v.clock.max(until);
                            // at the span's end, or at an `answered` inside it
                            match waits.bodies.len() > v.gstack.len() {
                                true => drop(waits.bodies.pop()),
                                false => waits.bodies[depth].1 = i64::MIN,
                            }
                            // the group that waited is over now, its lane where it stood
                            if let Some((m, c, d)) = waits.ended.take() {
                                v.judged_instance(&mut run.shared.lock().unwrap(), m, c, d);
                            }
                            run.ready(p);
                        }
                    }
                    if let Some(q) = run.chains.get_mut(&exec) {
                        q.pop_front();
                        match q.front().copied() {
                            Some(n) => {
                                let v = run.lanes[n].vm.as_mut().expect("a lane waiting its turn has not ended");
                                v.clock = v.clock.max(end);
                                run.ready(n);
                            }
                            None => {
                                run.chains.remove(&exec);
                            }
                        }
                    }
                    if let Some(p) = parent {
                        let parent = &mut run.lanes[p];
                        parent.wait -= 1;
                        parent.until = parent.until.max(end);
                        parent.duntil = parent.duntil.max(dend);
                        if parent.wait == 0 {
                            parent.vm.as_mut().unwrap().clock = parent.until;
                            parent.vm.as_mut().unwrap().dclock = parent.duntil;
                            run.ready(p);
                        }
                    }
                }
            }
        }
    }

    /// The measured groups' judged instances of the timelines this walk has finished, as
    /// planned: (D on the planned clock, D on the demand clock) by measure (contract 0.37).
    pub fn take_groups(&mut self) -> BTreeMap<String, Vec<(i64, i64)>> {
        std::mem::take(&mut self.groups)
    }

    /// The tally of the timelines this walk has finished (`Tally`), taken.
    pub fn take_tally(&mut self) -> Tally {
        std::mem::take(&mut self.tally)
    }

    /// The demand this walk has stated so far (contract 0.30, `demand`): the sum of its
    /// statements' hashes (`demand_hash`) and how many there were. Of the abstract, its
    /// parameters, and the seeds alone: no run changes it.
    pub fn demand(&self) -> (u64, u64) {
        let live = self.tlrun.as_ref().map_or((0, 0), |r| r.shared.lock().unwrap().demand);
        (self.demand.0.wrapping_add(live.0), self.demand.1 + live.1)
    }

    /// Have the driver feed this walk's timelines of `order: "run"` (contract 0.30): each op of
    /// one comes with `TlAt::fed`, and its lane steps again once `feed` gave its completion.
    /// Call before the walk enters one. A walk told neither this nor `order_from_log` walks
    /// such a timeline as the plan.
    pub fn order_from_run(&mut self) {
        self.order_src = OrderSrc::Run;
    }

    /// Feed this walk's timelines of `order: "run"` from a run's log: `next` gives, for each op
    /// in planned order, the clock it was fed less its planned time.
    pub fn order_from_log(&mut self, next: OrderLog) {
        self.order_src = OrderSrc::Log(next);
    }

    /// Step no lane of a timeline of run order whose clock is past `now` (the run's clock, ns
    /// from the timeline's start): `next` gives `None` instead, and `waiting` says why.
    pub fn set_bound(&mut self, now: i64) {
        self.bound = now;
    }

    /// After `next` gave `None` with a timeline unfinished: the clock of the lane next to step
    /// (past the bound), or `Some(None)` when every lane left waits to be fed. `None`: the
    /// walk ended.
    pub fn waiting(&self) -> Option<Option<i64>> {
        self.tlrun.as_ref().and_then(|r| r.waiting)
    }

    /// The op lane `lane` of the timeline issued completed at `at`; the clock the lane has
    /// for it, which a log of the run records.
    pub fn feed(&mut self, lane: usize, at: i64, answer: Option<&str>) -> Result<i64> {
        match self.tlrun.as_mut() {
            Some(run) if run.fed => run.feed(lane, at, answer),
            _ => bail!("a lane fed outside a timeline whose order is the run's"),
        }
    }

    /// Have every timeline this walk enters note what it does to its lanes (`TlNote`) in
    /// `notes`, in the order the walk does it: each before the events of the lanes it names
    /// that follow it. Call before the walk enters one.
    pub fn note_lanes(&mut self, notes: Notes) {
        self.notes = Some(notes);
    }

    /// The op of the last `Event::Op`, again: for a driver that parked the walk at it and now
    /// has its result.
    pub fn current(&self) -> (Op<'_>, OpCtx<'_>) {
        let p = &self.pending;
        let path: &str = match &p.path {
            Some(path) => path,
            None => match self.stack.last() {
                Some(Cont::Io(io)) => &io.path,
                _ => "",
            },
        };
        (Op { kind: p.kind, path, path2: p.path2.as_deref(), offset: p.offset, len: p.len, bytes: p.bytes, aux: p.aux, expect: p.expect, positioned: p.positioned, seed: p.seed, capped: p.capped, content: p.content.as_ref() }, self.ctx())
    }

    /// The member a statement names (contract 0.31): its `index`, 0 when it gives none.
    fn member(&mut self, index: &'a Option<Expr>) -> ER<i64> {
        match index {
            Some(e) => Ok(self.expr(e)?.as_int()?),
            None => Ok(0),
        }
    }

    /// Member `w.2` of a cache or a resource is one its timeline declared, `0..count`.
    fn in_members(g: &TlShared<'a>, w: Waitable<'a>, kind: &str, name: &str) -> ER<()> {
        let count = g.members.get(&(w.0, w.1, 0)).copied().unwrap_or(1);
        if w.2 < 0 || w.2 >= count {
            return other(format!("{kind} `{name}`: index {}, outside its {count} members", w.2));
        }
        Ok(())
    }

    fn ctx(&self) -> OpCtx<'_> {
        OpCtx { template: self.template, actor: self.actor, indices: &self.indices_buf, phase: self.phases.last().map(|p| &**p) }
    }

    /// After an `Event::Fork`: the parent's position for the sub-actors (frames with the fork's
    /// frame last, visible bindings, phases, open files, as-written sums, the sub-actor body).
    pub fn snapshot(&self) -> Snapshot<'m, 'a> {
        let pf = self.pending_fork.as_ref().expect("snapshot without a pending fork");
        let mut fr = self.frames.clone();
        fr.push(Frame { name: pf.index, idx: pf.from, from: pf.from, step: pf.step, iters: pf.width, loader: pf.loader, fork: true });
        Self::snapshot_of(self.model, self.template, self.actor, self.actor_count, &fr, &self.scopes, &self.phases, &self.open, &self.written, self.at_shared(), pf.body)
    }

    /// After an `Event::Fork`: the driver runs the sub-actors itself; the walk continues after
    /// the node.
    pub fn accept_fork(&mut self) {
        self.pending_fork.take().expect("accept_fork without a pending fork");
    }

    /// After an `Event::Fork`: walk the sub-actors here, in index order (the dry run). Each
    /// sub-actor sees the parent's file state at the fork, never an earlier sibling's, and the
    /// parent's is restored after the last: what `snapshot`/`resume` give the drivers of `run`.
    pub fn inline_fork(&mut self) {
        let pf = self.pending_fork.take().expect("inline_fork without a pending fork");
        self.frames.push(Frame { name: pf.index, idx: pf.from, from: pf.from, step: pf.step, iters: pf.width, loader: pf.loader, fork: true });
        self.depth = self.frames.len();
        let (open, written) = (self.open.clone(), self.written.clone());
        self.stack.push(Cont::Fork { body: pf.body, iters: pf.width, k: 0, open, written });
    }

    fn push_body(&mut self, nodes: &'a [Node]) {
        self.scopes.push(ScopeLevel { bindings: HashMap::default(), arrays: HashMap::default(), body: nodes, depth: self.frames.len() });
        self.stack.push(Cont::Body { nodes, i: 0 });
    }

    fn push_loop(&mut self, index: &'a str, from: i64, step: i64, iters: i64, loader: bool, body: &'a [Node]) {
        self.frames.push(Frame { name: index, idx: from, from, step, iters, loader, fork: false });
        self.depth = self.frames.len();
        self.stack.push(Cont::Loop { body, from, step, iters, k: 0 });
    }
    fn wrap(&self, e: EvalError) -> anyhow::Error {
        let e = match e {
            EvalError::BelowFrom => anyhow!("`at` below the loop's start with no alternative arm"),
            EvalError::Deep => unreachable!("the outermost `at` evaluates what a nested one put off"),
            EvalError::Other(e) => e,
        };
        let pos: Vec<String> = self.frames.iter().map(|f| format!("{}={}", f.name, f.idx)).collect();
        e.context(format!("actor {}#{} at [{}]", self.template, self.actor, pos.join(", ")))
    }

    // ---- positions ----

    /// Count a judged instance of measured group `m` that ends here, started at `c` on the planned
    /// and `d` on the demand clock, and record it when `dry-run --instances` asks.
    fn judged_instance(&mut self, g: &mut TlShared<'a>, m: &str, c: i64, d: i64) {
        g.groups.entry(m.to_string()).or_default().push((self.clock - c, self.dclock - d));
        if let Some(names) = INSTANCES.get() {
            let rec = self.instance_record(m, names, c, d);
            g.tally.instances.push(rec);
        }
    }

    /// A judged measured-group instance for `dry-run --instances`: its lane's indices and the
    /// bindings `names` where it ended, its starts (`c` planned, `d` demand clock) and its D on
    /// both clocks.
    fn instance_record(&mut self, measure: &str, names: &[String], c: i64, d: i64) -> serde_json::Value {
        let indices: serde_json::Map<String, serde_json::Value> = (0..self.depth).map(|f| (self.frames[f].name.to_string(), self.frame_index(f).into())).collect();
        let mut values = serde_json::Map::new();
        for n in names {
            let v = match self.reference(n) {
                Ok(Value::Int(x)) => serde_json::Value::from(x),
                Ok(Value::Bool(b)) => serde_json::Value::from(b),
                _ => serde_json::Value::Null,
            };
            values.insert(n.clone(), v);
        }
        serde_json::json!({"measure": measure, "actor": self.actor, "indices": indices, "values": values,
            "plan_start_ns": c, "start_ns": d, "planned_ns": self.clock - c, "demand_ns": self.dclock - d})
    }

    fn frame_index(&self, f: usize) -> i64 {
        for s in self.shifts.iter().rev() {
            if s.frame == f {
                return s.idx;
            }
        }
        self.frames[f].idx
    }

    /// `None` past 2^63-1 (a loop spanning more than 2^63 at an index `x @ i` names).
    fn frame_ordinal(&self, f: usize) -> Option<i64> {
        let fr = &self.frames[f];
        let i = self.frame_index(f);
        match i.checked_sub(fr.from) {
            Some(d) => Some(d.div_euclid(fr.step)),
            None => i64::try_from((i as i128 - fr.from as i128).div_euclid(fr.step as i128)).ok(),
        }
    }

    fn indices(&self, depth: usize) -> Vec<i64> {
        (0..depth).map(|f| self.frame_index(f)).collect()
    }

    /// The actor instance a draw or a `demand` is keyed with: the instance's id, or, on a lane
    /// of a timeline keyed by its lanes (contract 0.31), `LANE_KEYED` in its place on every
    /// instance.
    fn key_actor(&self) -> i64 {
        if self.lane_keys.is_some() { LANE_KEYED } else { self.actor }
    }

    fn draw_key(&self, site: u64) -> u64 {
        let idx = self.indices(self.depth);
        position_key(self.model.cfg.seed, self.key_actor() as u64, site, &idx)
    }

    // ---- public evaluation entry points (used by the model builder) ----

    /// `e`'s value (brief item 94's fold of a constant subexpression).
    pub fn eval_value(&mut self, e: &'a Expr) -> Result<Value<'a>> {
        self.expr(e).map_err(|e| self.wrap(e))
    }

    pub fn eval_int(&mut self, e: &'a Expr) -> Result<i64> {
        self.expr(e).map_err(|e| self.wrap(e))?.as_int()
    }

    pub fn resolve_distref(&mut self, d: &'a DistRef) -> Result<RDist<'a>> {
        self.distref(d).map_err(|e| self.wrap(e))
    }

    pub fn resolve_dist(&mut self, d: &'a Dist) -> Result<RDist<'a>> {
        self.dist(d).map_err(|e| self.wrap(e))
    }

    // ---- expressions ----

    fn expr(&mut self, e: &'a Expr) -> ER<Value<'a>> {
        let node = match e {
            Expr::Lit(l) => return Ok(Value::from_literal(l)),
            Expr::Node(n) => n.as_ref(),
        };
        Ok(match node {
            ExprNode::Param(name) => self.param(name)?,
            ExprNode::Index(name) => self.index(name)?,
            ExprNode::Ref(name) => self.reference(name)?,
            ExprNode::At { name, index } => {
                let i = self.expr(index)?.as_int()?;
                self.at(name, i)?
            }
            ExprNode::Actor(ActorAttr::Id) => Value::Int(self.actor),
            ExprNode::Actor(ActorAttr::Count) => Value::Int(self.actor_count),
            ExprNode::Draw(d) => {
                let rd = self.distref(&d.dist)?;
                let mut w = Words::new(self.draw_key(d.site.get()));
                sample(&rd, &mut w, None)?
            }
            ExprNode::Elem { array, index } => {
                let i = self.expr(index)?.as_int()?;
                self.not_of_shifted_loop(array, "elem")?;
                if let Some(a) = self.computed(array) {
                    if i < 0 || i as usize >= a.len() {
                        return other(format!("elem: index {i} outside array `{array}` of {}", a.len()));
                    }
                    return Ok(a[i as usize].clone());
                }
                let a = self.array(array, "elem")?;
                if i < 0 || i as usize >= a.len() {
                    return other(format!("elem: index {i} outside parameter array `{array}` of {}", a.len()));
                }
                Value::from_pvalue(&a[i as usize])
            }
            ExprNode::Len(array) => {
                self.not_of_shifted_loop(array, "len")?;
                match self.computed(array) {
                    Some(a) => Value::Int(a.len() as i64),
                    None => Value::Int(self.array(array, "len")?.len() as i64),
                }
            }
            // of an array a `holds` or a `set` bound, ascending and distinct (contract 0.28)
            ExprNode::Run { array, from } => {
                self.positional_only("run")?;
                let from = self.expr(from)?.as_int()?;
                let a = self.set_of(array, "run")?;
                let at = a.partition_point(|&x| x < from);
                Value::Int(a[at..].iter().zip(from..).take_while(|(x, want)| *x == want).count() as i64)
            }
            ExprNode::Below { array, bound } => {
                self.positional_only("below")?;
                let bound = self.expr(bound)?.as_int()?;
                let a = self.set_of(array, "below")?;
                Value::Int(a.partition_point(|&x| x < bound) as i64)
            }
            ExprNode::Now(_) => {
                self.positional_only("now")?;
                if self.tl.is_none() {
                    return other("now: outside a timeline, where nothing is planned (V30)");
                }
                Value::Int(self.clock)
            }
            // the run's clock (contract 0.41, V46): what `aeiou run` set, 0 in a dry run
            ExprNode::Clock(_) => Value::Int(crate::clock::now()),
            ExprNode::Word(_) => Value::Int(self.word),
            ExprNode::Field(name) => match self.fields.as_ref().and_then(|f| f.get(name.as_str())) {
                Some(v) => v.clone(),
                None => return other(format!("field `{name}`: outside the content of a write to an object that has it (V48)")),
            },
            ExprNode::DemandNow(_) => {
                self.positional_only("demand_now")?;
                if self.tl.is_none() {
                    return other("demand_now: outside a timeline, where nothing is planned (V41)");
                }
                Value::Int(self.dclock)
            }
            ExprNode::Cached(a) => match self.cached {
                Some(v) => Value::Int(v[*a as usize]),
                None => return other(format!("cached `{}`: outside a cache's `order` (V33)", a.name())),
            },
            ExprNode::Used(cr) | ExprNode::Entries(cr) => {
                let (what, i) = if matches!(node, ExprNode::Used(_)) { ("used", 0) } else { ("entries", 1) };
                self.positional_only(what)?;
                let c = cr.name();
                // the member, before the timeline is looked at: its index may read anything a
                // lane may (contract 0.31); in a cache's own `evict` it is the member ticked
                let m = match (self.tier_state, cr.index()) {
                    (None, Some(e)) => self.expr(e)?.as_int()?,
                    _ => 0,
                };
                match (self.tier_state, &self.tl) {
                    (Some((own, v)), _) if own == c => Value::Int(v[i]),
                    (Some((own, _)), _) => return other(format!("{what}: cache `{c}` in the `evict` of cache `{own}`, which reads its own alone (V33)")),
                    (None, Some(tl)) => {
                        // never under the timeline's lock: the validator keeps these out of an
                        // `order` and a rule, which alone are evaluated while it is held
                        let Ok(g) = tl.try_lock() else {
                            return other(format!("{what}: cache `{c}` read while the timeline's state is being changed (V33)"));
                        };
                        Self::in_members(&g, (c, "", m), "cache", c)?;
                        match g.tiers.get(&(c, "", m)) {
                            Some(t) => Value::Int(if i == 0 { t.used } else { t.entries.len() as i64 }),
                            None => return other(format!("{what}: no timeline declares cache `{c}` around it (V33)")),
                        }
                    }
                    (None, None) => return other(format!("{what}: no timeline declares cache `{c}` around it (V33)")),
                }
            }
            ExprNode::Member(_) => match self.victim {
                Some(_) => Value::Int(self.victim_member),
                None => return other("member: outside a cache's `on_evict` body (V35)"),
            },
            ExprNode::Victim(_) => match self.victim {
                Some(k) => Value::Int(k),
                None => return other("victim: outside a cache's `on_evict` body (V35)"),
            },
            ExprNode::Published(arg) => {
                self.positional_only("published")?;
                let group = self.group(arg.group())?;
                let tl = self.timeline(arg.timeline(), "published")?;
                let n = tl.lock().unwrap().entries.get(&group).map_or(0, Vec::len);
                Value::Int(n as i64)
            }
            ExprNode::Entry { timeline, group, index, key } => {
                self.positional_only("entry")?;
                let gr = self.group(group.as_ref())?;
                let n = self.expr(index)?.as_int()?;
                let tl = self.timeline(timeline, "entry")?;
                let g = tl.lock().unwrap();
                let held = g.entries.get(&gr).map_or(&[][..], Vec::as_slice);
                let Some((_, vals)) = usize::try_from(n).ok().and_then(|i| held.get(i)) else {
                    let of = if group.is_some() { format!(" of group {gr}") } else { String::new() };
                    return other(format!("entry {n}{of} of timeline `{timeline}`: {} published", held.len()));
                };
                match vals.iter().find(|(k, _)| k == key) {
                    Some((_, v)) => v.clone(),
                    None => return other(format!("entry {n} of timeline `{timeline}` has no `{key}`")),
                }
            }
            ExprNode::Prev { name, init } => self.prev(name, init)?,
            ExprNode::Fresh(f) => {
                let n = self.expr(&f.n)?.as_int()?;
                if n < 0 {
                    return other(format!("fresh: {n} blocks"));
                }
                Value::Seq(seq::run(self.draw_key(f.site.get()), n))
            }
            ExprNode::Shared { id, n } => {
                let id = self.expr(id)?.as_int()?;
                let n = self.expr(n)?.as_int()?;
                if n < 0 {
                    return other(format!("shared: {n} blocks"));
                }
                Value::Seq(seq::run(labeled_key(0, "shared", &[id as u64]), n))
            }
            ExprNode::Prefix([s, k]) => {
                let s = self.seq_of(s, "prefix")?;
                let k = self.expr(k)?.as_int()?;
                if !(0..=s.len()).contains(&k) {
                    return other(format!("prefix: {k} blocks of a sequence of {}", s.len()));
                }
                Value::Seq(seq::prefix(&s, k))
            }
            ExprNode::Cat([a, b]) => {
                let a = self.seq_of(a, "cat")?;
                let b = self.seq_of(b, "cat")?;
                if a.len().checked_add(b.len()).is_none() {
                    return other(format!("cat: a sequence of {} blocks and {} more passes 2^63-1", a.len(), b.len()));
                }
                Value::Seq(seq::cat(&a, &b))
            }
            ExprNode::SeqLen(s) => Value::Int(self.seq_of(s, "seq_len")?.len()),
            ExprNode::Permute(pm) => {
                let n = self.expr(&pm.n)?.as_int()?;
                let seed = self.expr(&pm.seed)?.as_int()?;
                let at = self.expr(&pm.at)?.as_int()?;
                match crate::permute::ior_lfsr(n, seed, at) {
                    Ok(v) => Value::Int(v),
                    Err(e) => return other(e.to_string()),
                }
            }
            // contract 0.43, V51: the name the handle's path ends in, against the glob
            ExprNode::NameMatches(nm) => {
                let glob = match nm.parsed.get_or_init(|| crate::glob::Glob::parse(&nm.glob)) {
                    Ok(g) => g,
                    Err(e) => return other(format!("name_matches: `{}`: {e} (V51)", nm.glob)),
                };
                let path = match self.handle(&nm.of)? {
                    HVal::Object { path, .. } => path,
                    _ => self.target(&nm.of)?.path,
                };
                Value::Bool(glob.matches(crate::glob::name_of(&path)))
            }
            // contract 0.43, V52: the entry whose band or key holds `at`, its value alone evaluated
            ExprNode::Table(t) => return self.table(t),
            ExprNode::ChunkKey { seq: s, chunk, per } => {
                let s = self.seq_of(s, "chunk_key")?;
                let c = self.expr(chunk)?.as_int()?;
                let per = self.expr(per)?.as_int()?;
                let keys = self.chunk_keys(&s, per, "chunk_key")?;
                match usize::try_from(c).ok().and_then(|i| keys.get(i)) {
                    Some(h) => Value::Int(seq::key(*h)),
                    None => return other(format!("chunk_key: chunk {c} of a sequence of {} whole chunks of {per}", keys.len())),
                }
            }
            ExprNode::Sum(array) => {
                let mut int = 0i64;
                let mut float = 0f64;
                let mut any_float = false;
                for x in self.array(array, "sum")? {
                    match Value::from_pvalue(x) {
                        Value::Int(n) => int = int.checked_add(n).ok_or_else(|| anyhow!("sum: the integers of `{array}` pass 2^63-1"))?,
                        Value::Float(f) => {
                            any_float = true;
                            float += f;
                        }
                        // rule V27 refuses a `sum` over a parameter whose elements are not numbers
                        v => return other(format!("sum: element of `{array}` is {}", v.kind())),
                    }
                }
                if any_float { Value::Float(float + int as f64) } else { Value::Int(int) }
            }
            ExprNode::Size(h) => {
                let hv = self.handle(h)?;
                Value::Int(self.size_of(&hv)?)
            }
            ExprNode::Offset(h) => {
                let hv = self.handle(h)?;
                Value::Int(self.offset_of(&hv)?)
            }
            ExprNode::UnitIndex(h) => {
                let hv = self.handle(h)?;
                match hv {
                    HVal::Sample { ds, id } => Value::Int(self.model.datasets[ds].unit_of_sample(id)?),
                    HVal::Unit { u, .. } | HVal::Column { u, .. } => Value::Int(u),
                    _ => return other("unit_index: not a sample, unit, or column handle"),
                }
            }
            ExprNode::Units(h) => {
                let hv = self.handle(h)?;
                let (ds, file) = match hv {
                    HVal::Sample { ds, id } => (ds, self.container_of(ds, id)),
                    HVal::File { ds, file } | HVal::Unit { ds, file, .. } | HVal::Column { ds, file, .. } => (ds, file),
                    _ => return other("units: not a file, sample, or unit handle"),
                };
                Value::Int(self.model.datasets[ds].units_in_file(file)?)
            }
            ExprNode::Chunks(h) => {
                let hv = self.handle(h)?;
                let (ds, file) = match hv {
                    HVal::Sample { ds, id } => (ds, self.container_of(ds, id)),
                    HVal::File { ds, file } => (ds, file),
                    _ => return other("chunks: not a file or sample handle"),
                };
                Value::Int(self.model.datasets[ds].chunks(file)?)
            }
            ExprNode::Count(name) => Value::Int(self.model.datasets[self.model.dataset(name)?].count()),
            ExprNode::Dirs(name) => match &self.model.datasets[self.model.dataset(name)?] {
                DsMeta::Files { dirs: DirScheme::Unsupported, .. } => return other(format!("dirs: dataset `{name}` has several `id` fields in its directory part")),
                DsMeta::Files { ndirs, .. } => Value::Int(*ndirs),
                _ => return other(format!("dirs: `{name}` is not a files dataset")),
            },
            ExprNode::Add(a) => self.arith(a, |x, y| x.checked_add(y), |x, y| x + y, "add")?,
            ExprNode::Sub(a) => self.arith(a, |x, y| x.checked_sub(y), |x, y| x - y, "sub")?,
            ExprNode::Mul(a) => self.arith(a, |x, y| x.checked_mul(y), |x, y| x * y, "mul")?,
            ExprNode::Div(a) => self.arith(a, |x, y| floor_div(x, y), |x, y| (x / y).floor(), "div")?,
            ExprNode::Mod(a) => self.arith(a, |x, y| if y == 0 { None } else { x.checked_rem_euclid(y) }, |x, y| x.rem_euclid(y), "mod")?,
            ExprNode::CeilDiv(a) => self.arith(a, |x, y| x.checked_div(y).map(|q| q + (x % y != 0 && (x < 0) == (y < 0)) as i64), |x, y| (x / y).ceil(), "ceil_div")?,
            ExprNode::Min(a) => self.arith(a, |x, y| Some(x.min(y)), f64::min, "min")?,
            ExprNode::Max(a) => self.arith(a, |x, y| Some(x.max(y)), f64::max, "max")?,
            ExprNode::Neg(x) => match self.expr(x)? {
                Value::Int(n) => Value::Int(n.checked_neg().ok_or_else(|| anyhow!("neg overflow"))?),
                Value::Float(f) => Value::Float(-f),
                v => return other(format!("neg of {}", v.kind())),
            },
            ExprNode::Eq(a) => Value::Bool(self.compare(a, "eq")? == Some(std::cmp::Ordering::Equal)),
            ExprNode::Ne(a) => Value::Bool(self.compare(a, "ne")? != Some(std::cmp::Ordering::Equal)),
            ExprNode::Lt(a) => Value::Bool(self.compare(a, "lt")? == Some(std::cmp::Ordering::Less)),
            ExprNode::Le(a) => Value::Bool(matches!(self.compare(a, "le")?, Some(std::cmp::Ordering::Less | std::cmp::Ordering::Equal))),
            ExprNode::Gt(a) => Value::Bool(self.compare(a, "gt")? == Some(std::cmp::Ordering::Greater)),
            ExprNode::Ge(a) => Value::Bool(matches!(self.compare(a, "ge")?, Some(std::cmp::Ordering::Greater | std::cmp::Ordering::Equal))),
            ExprNode::And(a) => {
                for x in a {
                    if !self.expr(x)?.as_bool()? {
                        return Ok(Value::Bool(false));
                    }
                }
                Value::Bool(true)
            }
            ExprNode::Or(a) => {
                for x in a {
                    if self.expr(x)?.as_bool()? {
                        return Ok(Value::Bool(true));
                    }
                }
                Value::Bool(false)
            }
            ExprNode::Not(x) => Value::Bool(!self.expr(x)?.as_bool()?),
            ExprNode::Cond(c) => {
                let test = self.expr(&c.test)?.as_bool()?;
                let (first, second) = if test { (&c.then, &c.otherwise) } else { (&c.otherwise, &c.then) };
                match self.exprlike(first) {
                    Err(EvalError::BelowFrom) => self.exprlike(second)?,
                    r => r?,
                }
            }
        })
    }

    /// The `array` named `name` in scope, if one is.
    /// The integers of an array a `holds` or a `set` bound (contract 0.28).
    fn set_of(&self, name: &str, what: &str) -> ER<Vec<i64>> {
        match self.computed(name) {
            Some(a) => Ok(a.iter().map(|v| v.as_int()).collect::<Result<Vec<i64>>>()?),
            None => other(format!("{what}: `{name}` is no array a `holds` or a `set` bound before it (V33)")),
        }
    }

    fn computed(&self, name: &str) -> Option<Arc<[Value<'a>]>> {
        self.scopes.iter().rev().find_map(|s| s.arrays.get(name).cloned())
    }

    /// The timeline a `publish`, `published`, or `entry` names: the one this lane is in.
    fn timeline(&self, name: &str, what: &str) -> ER<Arc<Mutex<TlShared<'a>>>> {
        match &self.tl {
            Some(tl) if tl.lock().unwrap().name == name => Ok(tl.clone()),
            _ => other(format!("{what}: no timeline `{name}` encloses it (V30)")),
        }
    }

    /// A timeline's group (contract 0.17): 0 when none is given.
    fn group(&mut self, e: Option<&'a Expr>) -> ER<i64> {
        match e {
            Some(e) => Ok(self.expr(e)?.as_int()?),
            None => Ok(0),
        }
    }

    fn seq_of(&mut self, e: &'a Expr, what: &str) -> ER<Arc<Seq>> {
        match self.expr(e)? {
            Value::Seq(s) => Ok(s),
            v => other(format!("{what}: expected a seq, got {}", v.kind())),
        }
    }

    /// The chained hashes of `s`'s whole chunks of `per` blocks, from the walk's few latest.
    fn chunk_keys(&mut self, s: &Arc<Seq>, per: i64, what: &str) -> ER<Arc<Vec<u64>>> {
        if per <= 0 {
            return other(format!("{what}: `per` {per}, not positive"));
        }
        let n = s.len() / per;
        if n > MAX_ITEMS {
            return other(format!("{what}: a sequence of {n} whole chunks of {per}, past the {MAX_ITEMS} a walk may hash"));
        }
        if n > 0 && per > MAX_ITEMS {
            return other(format!("{what}: a sequence of {n} whole chunks of {per}, a chunk past the {MAX_ITEMS} blocks a walk may hash"));
        }
        // a key range asks for the same sequence's keys at every index: the latest first
        if let Some((q, p, keys)) = self.key_memo.last() {
            if Arc::ptr_eq(q, s) && *p == per {
                return Ok(keys.clone());
            }
        }
        if let Some(i) = self.key_memo.iter().position(|(q, p, _)| Arc::ptr_eq(q, s) && *p == per) {
            let m = self.key_memo.remove(i);
            let keys = m.2.clone();
            self.key_memo.push(m);
            return Ok(keys);
        }
        let keys = Arc::new(seq::chunk_hashes(s, per));
        if self.key_memo.len() == KEY_MEMO {
            self.key_memo.remove(0);
        }
        self.key_memo.push((s.clone(), per, keys.clone()));
        Ok(keys)
    }

    /// A value whose position is the step being walked (a timeline read, a `prev`) has none
    /// to give an `x @ i`, which recomputes a definition at another index.
    /// Room for `unit` more in a tier of capacity `cap`: a tier with timed eviction makes none
    /// at store (its victims go at its ticks, contract 0.19); another evicts the victims least in
    /// its order, noting their keys. Whether the room is there. `unit` is not negative, so the
    /// sums here stay in range whatever the capacity.
    fn make_room(t: &mut Tier<'a>, unit: i64, cap: i64, gone: &mut Vec<i64>) -> bool {
        if unit > cap {
            return false;
        }
        while t.used > cap - unit {
            if t.timed {
                return false;
            }
            let Some((_, victim)) = t.victims.pop_first() else {
                return false;
            };
            let v = t.entries.remove(&victim).expect("a victim is held in the cache");
            t.used -= v.size;
            t.unheld -= v.size;
            if t.keep {
                t.aside.insert(victim, v);
            }
            gone.push(victim);
        }
        true
    }

    /// A `probe`, `touch`, or `store`'s keys with their indices (contract 0.23): `key` with the
    /// range's `index` bound to `from`, `from + 1`, ..., `count` of them, as an `array`'s value
    /// is computed.
    fn keys(&mut self, keys: &'a Keys, what: &str) -> ER<Vec<(i64, i64)>> {
        let from = match &keys.from {
            Some(e) => self.expr(e)?.as_int()?,
            None => 0,
        };
        let n = self.expr(&keys.count)?.as_int()?;
        if n < 0 {
            return other(format!("{what}: count {n}"));
        }
        if n > MAX_ITEMS {
            return other(keys_past(what, n));
        }
        if from.checked_add(n).is_none() {
            return other(format!("{what}: {n} keys from {from} pass 2^63-1"));
        }
        // the common key, `chunk_key` of a bound sequence at the range's index: the sequence's
        // keys computed once and read at each index, the values and the refusal `chunk_key` gives
        if let (true, Expr::Node(k)) = (n > 0, &keys.key) {
            if let ExprNode::ChunkKey { seq: seq @ Expr::Node(sn), chunk: Expr::Node(cn), per } = &**k {
                let bound = matches!(&**sn, ExprNode::Ref(_));
                let at_index = matches!(&**cn, ExprNode::Index(i) if *i == keys.index);
                let fixed = match per {
                    Expr::Lit(_) => true,
                    Expr::Node(pn) => matches!(&**pn, ExprNode::Param(_) | ExprNode::Ref(_)),
                };
                if bound && at_index && fixed {
                    let s = self.seq_of(seq, "chunk_key")?;
                    let per = self.expr(per)?.as_int()?;
                    let all = self.chunk_keys(&s, per, "chunk_key")?;
                    let mut got = Vec::with_capacity(n as usize);
                    for c in from..from + n {
                        match usize::try_from(c).ok().and_then(|i| all.get(i)) {
                            Some(h) => got.push((seq::key(*h), c)),
                            None => return other(format!("chunk_key: chunk {c} of a sequence of {} whole chunks of {per}", all.len())),
                        }
                    }
                    return Ok(got);
                }
            }
        }
        self.frames.push(Frame { name: keys.index.as_str(), idx: from, from, step: 1, iters: n, loader: false, fork: false });
        self.depth = self.frames.len();
        let mut got = Vec::with_capacity(n as usize);
        let mut r = Ok(());
        for j in 0..n {
            // a frame's `idx` is the index's value
            self.frames.last_mut().unwrap().idx = from + j;
            match self.expr(&keys.key).and_then(|v| Ok(v.as_int()?)) {
                Ok(k) => got.push((k, from + j)),
                Err(e) => {
                    r = Err(e);
                    break;
                }
            }
        }
        self.frames.pop();
        self.depth = self.frames.len();
        r?;
        Ok(got)
    }

    /// The enclosing timeline, for a statement that names one of its caches (V33).
    fn cache_of(&self, cache: &str, what: &str) -> ER<Arc<Mutex<TlShared<'a>>>> {
        match self.tl.clone() {
            Some(tl) => Ok(tl),
            None => other(format!("{what}: no timeline declares cache `{cache}` around it (V33)")),
        }
    }

    /// A tier's `order` values for an entry with these attributes (contract 0.18).
    fn order_of(&mut self, order: &'a [Expr], attrs: [i64; 6]) -> ER<Vec<i64>> {
        let saved = self.cached.replace(attrs);
        let r = order.iter().map(|e| self.expr(e).and_then(|v| Ok(v.as_int()?))).collect();
        self.cached = saved;
        r
    }

    /// A hold this lane is about to take is not one it holds (contract 0.18).
    fn not_held(&self, hold: &str, what: &str) -> ER<()> {
        if self.holds.iter().any(|(h, _)| *h == hold) {
            return other(format!("{what}: this lane holds `{hold}` already; `release` it first (V34)"));
        }
        Ok(())
    }

    fn positional_only(&self, what: &str) -> ER<()> {
        if self.shifts.is_empty() {
            return Ok(());
        }
        let rule = match what {
            "prev" => "V31",
            "used" | "entries" | "run" | "below" => "V33",
            _ => "V30",
        };
        other(format!("`{what}` under `@`: its value is the one the step being walked sees, which `@` cannot recompute at another index; carry it with `prev` ({rule})"))
    }

    /// Under an `x @ i`, an array bound in the loop being shifted, or in one inside it, is the
    /// one of the step being walked, which `@` cannot recompute at another index; one bound
    /// outside that loop is the same at every index of it, and read as anywhere (RC2 review:
    /// the first was read too, for its value at the current index).
    fn not_of_shifted_loop(&self, array: &str, what: &str) -> ER<()> {
        let Some(top) = self.shifts.last() else { return Ok(()) };
        match self.scopes.iter().rev().find(|s| s.arrays.contains_key(array)) {
            Some(s) if s.depth > top.frame => other(format!("`{what}` of `{array}` under `@`: an array bound in the loop `@` steps back in, the one the step being walked sees, which `@` cannot recompute at another index; carry the value with `prev` (V33)")),
            _ => Ok(()),
        }
    }

    /// The level, definition, and loop frame of the `let` `name` a `prev` or a kept value
    /// names: as `at` finds it, the body's own `let` else the binding in scope.
    fn prev_target(&self, name: &str) -> Option<(usize, &'a ExprLike)> {
        let here = self.scopes.len() - 1;
        if let Some((_, def)) = Self::find_let(self.scopes[here].body, name) {
            return Some((here, def));
        }
        self.scopes[..here].iter().enumerate().rev().find_map(|(l, s)| s.bindings.get(name).map(|b| (l, b.def)))
    }

    /// `prev(name, init)`: the value `name`'s `let` took in the previous iteration of its loop
    /// under the same outer indices, `init` in the loop's first.
    fn prev(&mut self, name: &str, init: &'a Expr) -> ER<Value<'a>> {
        self.positional_only("prev")?;
        let Some((level, def)) = self.prev_target(name) else {
            return other(format!("prev: no `let` of `{name}` in scope (V31)"));
        };
        let depth = self.scopes[level].depth;
        if depth == 0 {
            return other(format!("prev: `{name}` is not bound in a loop's body (V31)"));
        }
        // a sub-actor has not walked its parent's loop, whether a thread or a lane of its own
        // walks it or, in the dry run, this walk does in its place (RC2 review: that one read
        // the parent's value, so a dry run passed what every run failed)
        if self.frames[depth..].iter().any(|f| f.fork) {
            return other(format!("prev: `{name}` is bound in a loop outside the `parallel`, `loader`, or `timeline` it is read in, whose sub-actors have not walked that loop; bind the `prev` with a `let` before the fork and read that (V31)"));
        }
        let f = self.frames[depth - 1];
        let before = f.idx.wrapping_sub(f.step);
        let outer: Vec<i64> = (0..depth - 1).map(|i| self.frames[i].idx).collect();
        if let Some(s) = self.prev_slots.get(&(def as *const ExprLike as usize)).filter(|s| s.outer == outer) {
            if s.cur.0 == before {
                return Ok(s.cur.1.clone());
            }
            if let Some((i, v)) = &s.prev {
                if s.cur.0 == f.idx && *i == before {
                    return Ok(v.clone());
                }
            }
        }
        if f.idx == f.from {
            return self.expr(init);
        }
        other(format!("prev: `{name}` has no value at index {before} of its loop `{}`", f.name))
    }

    /// Keep a value a `prev` may read: the `let` just evaluated, at its loop's index.
    fn keep_for_prev(&mut self, def: &'a ExprLike, v: Value<'a>) {
        let depth = self.scopes.last().unwrap().depth;
        if depth == 0 || !self.shifts.is_empty() {
            return;
        }
        let idx = self.frames[depth - 1].idx;
        let outer: Vec<i64> = (0..depth - 1).map(|i| self.frames[i].idx).collect();
        let key = def as *const ExprLike as usize;
        let slots = Arc::make_mut(&mut self.prev_slots);
        match slots.get_mut(&key) {
            Some(s) if s.outer == outer && s.cur.0 != idx => {
                let old = std::mem::replace(&mut s.cur, (idx, v));
                s.prev = Some(old);
            }
            Some(s) if s.outer == outer => s.cur = (idx, v),
            _ => {
                slots.insert(key, PrevSlot { outer, cur: (idx, v), prev: None });
            }
        }
    }

    fn arith(&mut self, a: &'a [Expr; 2], int: impl Fn(i64, i64) -> Option<i64>, float: impl Fn(f64, f64) -> f64, name: &str) -> ER<Value<'a>> {
        let x = self.expr(&a[0])?;
        let y = self.expr(&a[1])?;
        match (&x, &y) {
            (Value::Int(x), Value::Int(y)) => match int(*x, *y) {
                Some(v) => Ok(Value::Int(v)),
                None => other(format!("{name}: overflow or division by zero ({x}, {y})")),
            },
            (Value::Int(_) | Value::Float(_), Value::Int(_) | Value::Float(_)) => Ok(Value::Float(float(x.as_f64()?, y.as_f64()?))),
            _ => other(format!("{name}: operands are {} and {}", x.kind(), y.kind())),
        }
    }

    /// `None` when the values are of different kinds or one is `none` (then only `eq`/`ne` are
    /// meaningful and they compare as unequal).
    fn compare(&mut self, a: &'a [Expr; 2], name: &str) -> ER<Option<std::cmp::Ordering>> {
        let x = self.expr(&a[0])?;
        let y = self.expr(&a[1])?;
        Ok(match (&x, &y) {
            (Value::Int(x), Value::Int(y)) => Some(x.cmp(y)),
            (Value::Int(_) | Value::Float(_), Value::Int(_) | Value::Float(_)) => x.as_f64()?.partial_cmp(&y.as_f64()?),
            (Value::Str(x), Value::Str(y)) => Some(x.cmp(y)),
            (Value::Bool(x), Value::Bool(y)) => Some(x.cmp(y)),
            (Value::None, Value::None) => Some(std::cmp::Ordering::Equal),
            (Value::None, _) | (_, Value::None) => None,
            (Value::Handle(x), Value::Handle(y)) => {
                if x == y { Some(std::cmp::Ordering::Equal) } else { None }
            }
            _ => return other(format!("{name}: cannot compare {} with {}", x.kind(), y.kind())),
        })
    }

    /// A `table`'s lookup (contract 0.43, V52). Its bounds or keys are literals and parameters,
    /// fixed before the run; their order is checked here, where a parameter's value is known.
    fn table(&mut self, t: &'a crate::ast::Table) -> ER<Value<'a>> {
        let at = self.expr(&t.at)?.as_int()?;
        let Some((b, exact)) = t.bounds() else {
            return other("table: one of `from` and `keys` (V52)");
        };
        let what = if exact { "keys" } else { "from" };
        let disorder = |list: &[i64]| {
            list.windows(2)
                .find(|w| if exact { w[0] >= w[1] } else { w[0] > w[1] })
                .map(|w| format!("table: `{what}` not in order, {} before {} (V52)", w[0], w[1]))
        };
        // a list of integer literals is made and judged once (brief item 94)
        let literal = match b {
            crate::ast::Bounds::List(l) => t
                .literal
                .get_or_init(|| {
                    let v: Option<Vec<i64>> = l.iter().map(|e| match e {
                        Expr::Lit(crate::ast::Literal::Int(n)) => Some(*n),
                        _ => None,
                    }).collect();
                    v.map(|v| match disorder(&v) {
                        Some(e) => Err(e),
                        None => Ok(v),
                    })
                })
                .as_ref(),
            crate::ast::Bounds::Array(_) => None,
        };
        let owned: Vec<i64>;
        let list: &[i64] = match (literal, b) {
            (Some(Ok(v)), _) => v,
            (Some(Err(e)), _) => return other(e.clone()),
            (None, crate::ast::Bounds::Array(name)) => {
                let a = self.array(name, "table")?;
                owned = a.iter().map(|v| Value::from_pvalue(v).as_int()).collect::<Result<_>>()?;
                &owned
            }
            (None, crate::ast::Bounds::List(l)) => {
                let mut v = Vec::with_capacity(l.len());
                for e in l {
                    v.push(self.expr(e)?.as_int()?);
                }
                owned = v;
                &owned
            }
        };
        if literal.is_none() {
            if let Some(e) = disorder(list) {
                return other(e);
            }
            // the checkers refuse it on the document and on the values given
            if let Some(v) = t.values.as_ref().filter(|v| v.len() != list.len()) {
                return other(format!("table: `values` holds {} for the {} of `{what}`; a value an entry (V52)", v.len(), list.len()));
            }
        }
        let chosen = if exact {
            list.binary_search(&at).ok()
        } else {
            let n = list.partition_point(|&x| x <= at);
            match &t.values {
                None => return Ok(Value::Int(n as i64)),
                Some(_) => n.checked_sub(1),
            }
        };
        match (chosen, &t.values) {
            (Some(i), Some(v)) => self.exprlike(&v[i]),
            (Some(i), None) => Ok(Value::Int(i as i64)),
            (None, _) => match &t.otherwise {
                Some(e) => self.exprlike(e),
                None => other(format!("table: {at} is in no entry and there is no `else` (V52)")),
            },
        }
    }

    fn exprlike(&mut self, v: &'a ExprLike) -> ER<Value<'a>> {
        match v {
            ExprLike::Expr(e) => self.expr(e),
            ExprLike::Dist(d) => Ok(Value::Dist(d)),
            ExprLike::Handle(h) => Ok(Value::Handle(self.handle(h)?)),
        }
    }

    /// A declared parameter's value in effect, or a reserved name's (contract 0.32): `replicas`
    /// and `gpus` the runner's, `tp` and `pp` 1 where undeclared (`{actor: count}` is the
    /// instance count).
    fn param(&self, name: &str) -> ER<Value<'a>> {
        let params: &'a Params = self.model.params;
        match params.values.get(name) {
            Some(v) => Ok(Value::from_pvalue(v)),
            None => match params.scale.get(name) {
                Some(n) => Ok(Value::Int(n)),
                None => other(format!("unknown param `{name}`")),
            },
        }
    }

    /// The elements of the parameter array `op` (`elem`, `len`, `sum`) reads; rule V27 refuses
    /// one that is not an array, by its value in effect.
    fn array(&self, name: &str, op: &str) -> ER<&'a [PValue]> {
        match self.param(name)? {
            Value::Array(a) => Ok(a),
            _ => other(format!("{op}: parameter `{name}` is not an array")),
        }
    }

    fn index(&self, name: &str) -> ER<Value<'a>> {
        if let Some(fields) = &self.fields {
            if let Some(v) = fields.get(name) {
                return Ok(v.clone());
            }
        }
        for f in (0..self.depth).rev() {
            if self.frames[f].name == name {
                return Ok(Value::Int(self.frame_index(f)));
            }
        }
        other(format!("index `{name}` not in scope"))
    }

    /// The position and definition of the first `let` of `name` in `body`.
    fn find_let(body: &'a [Node], name: &str) -> Option<(usize, &'a ExprLike)> {
        body.iter().enumerate().find_map(|(p, n)| match n {
            Node::Let { name: n, value } if n == name => Some((p, value)),
            _ => None,
        })
    }

    /// The position and definition of the last `let` of `name` in `body` before position `pos`:
    /// the one a `ref` written at `pos` reads.
    fn let_before(body: &'a [Node], pos: usize, name: &str) -> Option<(usize, &'a ExprLike)> {
        body[..pos.min(body.len())].iter().enumerate().rev().find_map(|(p, n)| match n {
            Node::Let { name: n, value } if n == name => Some((p, value)),
            _ => None,
        })
    }

    fn reference(&mut self, name: &str) -> ER<Value<'a>> {
        if let Some(fields) = &self.fields {
            if let Some(v) = fields.get(name) {
                return Ok(v.clone());
            }
        }
        // inside `x @ i`: the name resolves where x's definition is written. A sibling let
        // before it takes its value at the shifted index; else a binding of a scope enclosing
        // x's body, which the shift does not move.
        let below = match self.shifts.last() {
            None => self.scopes.len(),
            Some(top) => {
                let (body, pos) = (top.body, top.pos);
                if let Some((q, def)) = Self::let_before(body, pos, name) {
                    if let Some(v) = top.memo.get(&q) {
                        return Ok(v.clone());
                    }
                    // the sibling's own names resolve where it is written
                    self.shifts.last_mut().unwrap().pos = q;
                    let v = self.exprlike(def);
                    let top = self.shifts.last_mut().unwrap();
                    top.pos = pos;
                    let v = v?;
                    top.memo.insert(q, v.clone());
                    return Ok(v);
                }
                top.level
            }
        };
        for level in self.scopes[..below].iter().rev() {
            if let Some(b) = level.bindings.get(name) {
                return Ok(b.value.clone());
            }
        }
        if !self.shifts.is_empty() && self.scopes[below..].iter().any(|l| l.bindings.get(name).is_some_and(|b| b.walked)) {
            return other(format!("`{name}` under `@`: bound by a `lookup`, its value is the one the step being walked sees, which `@` cannot recompute at another index (V33)"));
        }
        other(format!("binding `{name}` not in scope (a forward reference needs `at`)"))
    }

    /// `x @ i`: the value `x` takes at index `i` of its loop. `x` is the binding the checkers
    /// resolve (rule V1, V3): a `let` of the body the `at` is written in, before or after it,
    /// else the binding in scope from an enclosing body; never an outer binding of the same
    /// name that the body shadows.
    fn at(&mut self, name: &str, i: i64) -> ER<Value<'a>> {
        // the body the `at` is written in: the definition being evaluated under a shift, else the running body
        let here = match self.shifts.last() {
            Some(top) => top.level,
            None => self.scopes.len() - 1,
        };
        let here_body = match self.shifts.last() {
            Some(top) => top.body,
            None => self.scopes[here].body,
        };
        let (level, pos, def) = if let Some((p, def)) = Self::find_let(here_body, name) {
            (here, p, def)
        } else if let Some((l, b)) = self.scopes[..here].iter().enumerate().rev().find_map(|(l, s)| s.bindings.get(name).map(|b| (l, b))) {
            let Some(p) = b.body.iter().position(|n| matches!(n, Node::Let { value, .. } if std::ptr::eq(value, b.def))) else {
                return other(format!("`{name} @`: bound in a measured group, and read with `@` after it, which the runner does not recompute"));
            };
            if !std::ptr::eq(b.body, self.scopes[l].body) {
                return other(format!("`{name} @`: bound in a measured group, and read with `@` after it, which the runner does not recompute"));
            }
            (l, p, b.def)
        } else {
            return other(format!("`at` names unknown binding `{name}`"));
        };
        let depth = self.scopes[level].depth;
        let body = self.scopes[level].body;
        if depth == 0 {
            return other(format!("`{name} @`: binding is outside any loop"));
        }
        let frame = depth - 1;
        if i < self.frames[frame].from {
            return Err(EvalError::BelowFrom);
        }
        let link = AtLink { level, frame, pos, def, idx: i };
        // a namespace's field values are not part of the key, so nothing is kept under them
        let key = if self.fields.is_none() { Some(self.at_key(&link)) } else { None };
        if let Some(v) = key.as_ref().and_then(|k| self.at_cache.get_mut().get(k)) {
            return v.ok_or(EvalError::BelowFrom);
        }
        // Rule V3 says an `at` inside a loop body's own bindings goes to a strictly smaller index.
        // The checkers prove it; this is the net under a proof they got wrong: a body already
        // being evaluated at index j may only be asked for an index below j, or the recursion
        // never ends (it ended in a stack overflow).
        if let Some(s) = self.shifts.iter().rev().find(|s| s.frame == frame && std::ptr::eq(s.body, body)) {
            if i >= s.idx {
                return other(format!("`{name} @ {i}`: index not below {}, the index of its loop body already being evaluated (rule V3: an `at` on a binding of the same loop body must go to a smaller index)", s.idx));
            }
        }
        let here = 0u8;
        let here = std::ptr::from_ref(&here) as usize;
        let r = if self.shifts.is_empty() {
            self.at_base = here;
            match self.at_eval(&link) {
                Err(EvalError::Deep) => self.at_deep(name, &link),
                r => r,
            }
        } else if self.at_base.abs_diff(here) < AT_STACK {
            self.at_eval(&link)
        } else if key.is_some() {
            self.at_put_off = Some(link);
            return Err(EvalError::Deep);
        } else {
            return Self::at_too_deep(name, i);
        };
        if let (Some(k), Ok(v)) = (key, &r) {
            self.at_cache.get_mut().insert(k, Some(v.clone()));
        }
        r
    }

    /// The `x @ i` values a sub-actor starts with, or a lane of a timeline.
    fn at_shared(&self) -> AtCache<'a> {
        self.at_cache.borrow_mut().share()
    }

    fn at_key(&self, l: &AtLink<'a>) -> AtKey {
        (l.def as *const ExprLike as usize, l.idx, (0..l.frame).map(|f| self.frame_index(f)).collect())
    }

    /// The value of `l`'s definition with its loop at `l.idx`. One bound around a timeline keyed
    /// by its lanes draws with the actor's key, as its `let` did (RC2 review: it drew with the
    /// lanes', so on every instance but the first `x @ i` was not `x`).
    fn at_eval(&mut self, l: &AtLink<'a>) -> ER<Value<'a>> {
        let (saved_depth, saved_keys) = (self.depth, self.lane_keys);
        self.lane_keys = saved_keys.filter(|&around| l.level >= around);
        self.shifts.push(Shift { frame: l.frame, idx: l.idx, body: self.scopes[l.level].body, level: l.level, pos: l.pos, memo: HashMap::default() });
        self.depth = l.frame + 1;
        let r = self.exprlike(l.def);
        (self.depth, self.lane_keys) = (saved_depth, saved_keys);
        self.shifts.pop();
        r
    }

    /// The outermost `x @ i` whose evaluation put a link off for want of stack: a chain first
    /// read far from its start, in a sub-actor or ahead of the loop. The link is evaluated from
    /// here and kept, as is any it puts off in its turn, the last put off first; then the one
    /// that wanted it again, which finds it. So a chain of any length takes `AT_STACK` of stack,
    /// and each of its definitions is evaluated at most twice. (RC2 review: the recursion was as
    /// deep as the chain was long, and the process aborted.)
    fn at_deep(&mut self, name: &str, first: &AtLink<'a>) -> ER<Value<'a>> {
        let mut todo = vec![*first];
        // the link put off last, and how often in a row: found again once kept, unless the cache
        // shed it, which it cannot do each time (a shed leaves half of it free)
        let (mut last, mut again) = (None, 0);
        let mut r = Err(EvalError::Deep);
        loop {
            match r {
                Err(EvalError::Deep) => {
                    let l = self.at_put_off.take().expect("a link put off is left here");
                    let k = self.at_key(&l);
                    again = if last.as_ref() == Some(&k) { again + 1 } else { 0 };
                    if again > 3 {
                        return Self::at_too_deep(name, first.idx);
                    }
                    last = Some(k);
                    todo.push(l);
                }
                Err(EvalError::Other(e)) => return Err(EvalError::Other(e)),
                r if todo.len() == 1 => return r,
                r => {
                    let k = self.at_key(&todo.pop().unwrap());
                    self.at_cache.get_mut().insert(k, r.ok());
                }
            }
            r = self.at_eval(todo.last().expect("ends with the first link"));
        }
    }

    fn at_too_deep<T>(name: &str, i: i64) -> ER<T> {
        other(format!("`{name} @ {i}`: a chain of `@` too deep for the walk's stack"))
    }

    // ---- distributions ----

    fn distref(&mut self, d: &'a DistRef) -> ER<RDist<'a>> {
        match d {
            DistRef::Dist(d) => self.dist(d),
            DistRef::Expr(e) => match self.expr(e)? {
                Value::Dist(d) => {
                    if let Some(r) = self.model.param_dists.get(&(d as *const Dist as usize)) {
                        return Ok(r.clone());
                    }
                    self.dist(d)
                }
                v => Ok(RDist::Const(v)),
            },
        }
    }

    fn dist(&mut self, d: &'a Dist) -> ER<RDist<'a>> {
        Ok(match d {
            Dist::Const(e) => RDist::Const(self.expr(e)?),
            Dist::Uniform { lo, hi } => RDist::Uniform { lo: self.expr(lo)?.as_int()?, hi: self.expr(hi)?.as_int()? },
            Dist::Uniform64 {} => RDist::Uniform64,
            Dist::Normal { mean, sd, min, max } => RDist::Normal {
                mean: self.expr(mean)?.as_f64()?,
                sd: self.expr(sd)?.as_f64()?,
                min: self.opt_f64(min)?,
                max: self.opt_f64(max)?,
            },
            Dist::Lognormal { median, sigma, min, max } => RDist::Lognormal {
                median: self.expr(median)?.as_f64()?,
                sigma: *sigma,
                min: self.opt_f64(min)?,
                max: self.opt_f64(max)?,
            },
            Dist::Empirical { values, weights } => {
                let mut cum = Vec::with_capacity(weights.len());
                let mut acc = 0.0;
                for w in weights {
                    acc += w;
                    cum.push(acc);
                }
                RDist::Empirical { values: values.iter().map(Value::from_literal).collect(), cum }
            }
            Dist::Zipf { s } => RDist::Zipf { s: *s },
            Dist::Hotset { fraction, weight } => RDist::Hotset { fraction: *fraction, weight: *weight },
            Dist::Mixture(arms) => {
                let mut out = Vec::with_capacity(arms.len());
                let mut total = 0.0;
                for arm in arms {
                    total += arm.weight;
                    let d = match &arm.dist {
                        None => None,
                        Some(d) => Some(self.distref(d)?),
                    };
                    out.push((arm.weight, d));
                }
                RDist::Mixture { arms: out, total }
            }
        })
    }

    fn opt_f64(&mut self, e: &'a Option<Box<Expr>>) -> ER<Option<f64>> {
        match e {
            None => Ok(None),
            Some(e) => Ok(Some(self.expr(e)?.as_f64()?)),
        }
    }

    // ---- handles ----

    fn container_of(&self, ds: usize, id: i64) -> i64 {
        match &self.model.datasets[ds] {
            DsMeta::Files { spf, .. } => id / spf,
            DsMeta::Array { .. } => 0,
        }
    }

    fn handle(&mut self, h: &'a Handle) -> ER<HVal> {
        Ok(match h {
            Handle::Ref(name) => match self.reference(name)? {
                Value::Handle(h) => h,
                v => return other(format!("`{name}` is a {}, not a handle", v.kind())),
            },
            Handle::File(f) => match (&f.dataset, &f.id, &f.of) {
                (Some(ds), Some(id), _) => {
                    let ds = self.model.dataset(ds)?;
                    let file = self.expr(id)?.as_int()?;
                    match &self.model.datasets[ds] {
                        DsMeta::Array { .. } => {
                            if file != 0 {
                                return other("an array dataset has one file, id 0");
                            }
                            HVal::ArrayFile { ds }
                        }
                        DsMeta::Files { .. } => match &f.chunk {
                            Some(k) => HVal::Chunk { ds, file, k: self.expr(k)?.as_int()? },
                            None => HVal::File { ds, file },
                        },
                    }
                }
                (_, _, Some(of)) => {
                    let inner = self.handle(of)?;
                    let (ds, file) = match inner {
                        HVal::Sample { ds, id } => (ds, self.container_of(ds, id)),
                        HVal::File { ds, file } => (ds, file),
                        HVal::Slot { ds, .. } | HVal::ArrayFile { ds } => (ds, 0),
                        HVal::Chunk { ds, file, .. } | HVal::Unit { ds, file, .. } | HVal::Column { ds, file, .. } => (ds, file),
                        other_h => return other(format!("file {{of}}: {other_h:?} has no container")),
                    };
                    match &f.chunk {
                        Some(k) => HVal::Chunk { ds, file, k: self.expr(k)?.as_int()? },
                        None => match &self.model.datasets[ds] {
                            DsMeta::Array { .. } => HVal::ArrayFile { ds },
                            _ => HVal::File { ds, file },
                        },
                    }
                }
                _ => return other("file handle needs {dataset, id} or {of}"),
            },
            Handle::Dir { dataset, id } => {
                let ds = self.model.dataset(dataset)?;
                HVal::Dir { ds, d: self.expr(id)?.as_int()? }
            }
            Handle::Inventory(dataset) => HVal::Inventory { ds: self.model.dataset(dataset)? },
            Handle::Object { namespace, fields } => {
                let ns = self.model.namespace(namespace)?;
                let meta = &self.model.namespaces[ns];
                let mut vals = Fields(Vec::with_capacity(fields.len()));
                for (name, e) in fields {
                    let v = self.expr(e)?;
                    match (meta.fields.get(name), &v) {
                        (Some(FieldType::Int), Value::Int(_)) | (Some(FieldType::Str), Value::Str(_)) => {}
                        // rounded as `as_int` rounds it, and refused where it does
                        (Some(FieldType::Int), Value::Float(_)) => {
                            v.as_int()?;
                        }
                        (Some(t), _) => return other(format!("object field `{name}` of `{namespace}` is {:?}, got {}", t, v.kind())),
                        (None, _) => unreachable!("object field `{name}` of `{namespace}`: the checkers refuse fields other than the namespace's"),
                    }
                    vals.insert(name.as_str(), v);
                }
                let path = meta.pattern.format(|f| match vals.get(f) {
                    Some(Value::Int(n)) => Some(FieldValue::Int(*n)),
                    Some(Value::Float(x)) => Some(FieldValue::Int(x.round() as i64)),
                    Some(Value::Str(s)) => Some(FieldValue::Str(s)),
                    _ => None,
                })?;
                // a content that reads the fields (contract 0.42): the integer ones' values
                let ints = if meta.content_fields {
                    let mut v = Vec::new();
                    for (name, t) in meta.fields {
                        if *t == FieldType::Int {
                            v.push(vals.get(name.as_str()).map_or(Ok(0), |x| x.as_int())?);
                        }
                    }
                    Some(Arc::from(v))
                } else {
                    None
                };
                let named = match meta.size {
                    None => Some(Named { ns, fields: meta.fields.keys().map(|f| vals.get(f).map(|v| match v {
                        Value::Str(s) => Ok(crate::writers::Field::Str(s.clone())),
                        v => v.as_int().map(crate::writers::Field::Int).map_err(EvalError::from),
                    }).transpose()).collect::<ER<_>>()? }),
                    Some(_) => None,
                };
                let size = match meta.size {
                    None => None,
                    Some(e) => {
                        let saved = self.fields.replace(vals);
                        let r = self.expr(e);
                        self.fields = saved;
                        Some(r?.as_int()?)
                    }
                };
                HVal::Object { ns, path: Arc::from(path), size, ints, named }
            }
            Handle::Unit(uh) => {
                let inner = self.handle(&uh.of)?;
                let index = match &uh.index {
                    Some(e) => Some(self.expr(e)?.as_int()?),
                    None => None,
                };
                match (inner, index) {
                    (HVal::Sample { ds, id }, None) => HVal::Unit { ds, file: self.container_of(ds, id), u: self.model.datasets[ds].unit_of_sample(id)? },
                    (HVal::Sample { ds, id }, Some(u)) => HVal::Unit { ds, file: self.container_of(ds, id), u },
                    (HVal::File { ds, file }, Some(u)) => HVal::Unit { ds, file, u },
                    (HVal::File { .. }, None) => return other("unit {of: file} needs an index"),
                    (h, _) => return other(format!("unit {{of}}: {h:?} is not a sample or file handle")),
                }
            }
            Handle::Column(ch) => {
                let inner = self.handle(&ch.of)?;
                let c = self.expr(&ch.index)?.as_int()?;
                match inner {
                    HVal::Unit { ds, file, u } => HVal::Column { ds, file, u, c },
                    HVal::Sample { ds, id } => HVal::Column { ds, file: self.container_of(ds, id), u: self.model.datasets[ds].unit_of_sample(id)?, c },
                    h => return other(format!("column {{of}}: {h:?} is not a unit or sample handle")),
                }
            }
            Handle::Consume(dataset) => {
                let ds = self.model.dataset(dataset)?;
                self.consume(ds)?
            }
            Handle::Pick(pick) => {
                let ds = self.model.dataset(&pick.dataset)?;
                let meta = &self.model.datasets[ds];
                let n = meta.draw_domain();
                if n == 0 {
                    return other(format!("pick from empty dataset `{}`", pick.dataset));
                }
                let mut w = Words::new(self.draw_key(pick.site.get()));
                let id = match &pick.dist {
                    None => w.next_range(0, n),
                    Some(d) => {
                        let rd = self.distref(d)?;
                        let perm = meta.rank_perm();
                        sample(&rd, &mut w, Some(&perm))?.as_int()?
                    }
                };
                if id < 0 || id >= n {
                    return other(format!("pick: id {id} outside dataset `{}` of {n}", pick.dataset));
                }
                match meta {
                    DsMeta::Files { access: Access::Stream, .. } => HVal::File { ds, file: id },
                    DsMeta::Files { .. } => HVal::Sample { ds, id },
                    DsMeta::Array { .. } => HVal::Slot { ds, c: id },
                }
            }
        })
    }

    /// `consume`: the next sample without replacement, by position (see the module doc).
    fn consume(&mut self, ds: usize) -> ER<HVal> {
        let depth = self.depth;
        if depth == 0 {
            return other("`consume` outside any loop");
        }
        let split = (0..depth).rev().find(|f| self.frames[*f].loader).unwrap_or(depth - 1);
        let mut b: i64 = 0;
        for f in 0..=split {
            b = b.checked_mul(self.frames[f].iters).and_then(|x| x.checked_add(self.frame_ordinal(f)?)).ok_or_else(|| anyhow!("position overflow"))?;
        }
        let mut j: i64 = 0;
        let mut batch: i64 = 1;
        for f in split + 1..depth {
            j = j.checked_mul(self.frames[f].iters).and_then(|x| x.checked_add(self.frame_ordinal(f)?)).ok_or_else(|| anyhow!("position overflow"))?;
            batch = batch.checked_mul(self.frames[f].iters).ok_or_else(|| anyhow!("batch size overflow"))?;
        }
        let meta = &self.model.datasets[ds];
        let n = meta.draw_domain();
        let g = self.actor_count;
        let per_epoch = g.checked_mul(batch).ok_or_else(|| anyhow!("gpus × batch overflow"))?;
        let epoch_len = n / per_epoch;
        if epoch_len == 0 {
            return other(format!("dataset `{}` has {n} samples, fewer than one batch across {g} actors ({batch} per batch)", meta.name()));
        }
        let epoch = b / epoch_len;
        let pos = (b % epoch_len).checked_mul(batch).and_then(|x| x.checked_add(j)).and_then(|x| x.checked_mul(g)).and_then(|x| x.checked_add(self.actor)).ok_or_else(|| anyhow!("position overflow"))?;
        let perm = meta.consume_perm(epoch)?;
        let id = perm.apply(pos as u64) as i64;
        Ok(if meta.access() == Access::Stream { HVal::File { ds, file: id } } else { HVal::Sample { ds, id } })
    }

    /// The unit lengths of a container file, computed once and held (bounded cache).
    fn unit_lens(&mut self, ds: usize, file: i64) -> ER<Arc<Vec<i64>>> {
        if let Some(v) = self.unit_lens.get(&(ds, file)) {
            return Ok(v.clone());
        }
        let v = Arc::new(self.model.datasets[ds].unit_lens(file)?);
        if self.unit_lens.len() >= 64 {
            self.unit_lens.clear();
        }
        self.unit_lens.insert((ds, file), v.clone());
        Ok(v)
    }

    /// A files dataset's file geometry, from `geom` or computed and held there; `None` when
    /// one sample fills the file (`file_size` is one draw) or `file_geom` refuses (the caller
    /// asks `DsMeta` again, for its error).
    fn file_geom(&mut self, ds: usize, file: i64) -> Option<Arc<FileGeom>> {
        self.file_geom_within(ds, file, GEOM_OFFSETS)
    }

    /// `file_geom` holding at most `max_offsets` offsets, the newest file's included (RC1
    /// review: the newest file was always kept, so a file of n samples held 8·n bytes).
    fn file_geom_within(&mut self, ds: usize, file: i64, max_offsets: usize) -> Option<Arc<FileGeom>> {
        let model = self.model;
        let meta = &model.datasets[ds];
        if !matches!(meta, DsMeta::Files { spf, .. } if *spf > 1) {
            return None;
        }
        if let Some(i) = self.geom.iter().rposition(|(k, _)| *k == (ds, file)) {
            let e = self.geom.remove(i);
            let g = e.1.clone();
            self.geom.push(e);
            return Some(g);
        }
        let g = Arc::new(meta.file_geom(file, max_offsets).ok()?);
        self.geom.push(((ds, file), g.clone()));
        while self.geom.len() > 1 && (self.geom.len() > GEOM_FILES || geom_held(&self.geom) > max_offsets) {
            self.geom.remove(0);
        }
        Some(g)
    }

    /// `DsMeta::file_size`, through `geom`.
    fn file_size(&mut self, ds: usize, file: i64) -> ER<i64> {
        match self.file_geom(ds, file) {
            Some(g) => Ok(g.size),
            None => Ok(self.model.datasets[ds].file_size(file)?),
        }
    }

    /// `DsMeta::sample_offset`, through `geom`.
    fn sample_offset(&mut self, ds: usize, id: i64) -> ER<i64> {
        self.sample_offset_within(ds, id, GEOM_OFFSETS)
    }

    /// `sample_offset` through a cache of at most `max_offsets` anchors.
    fn sample_offset_within(&mut self, ds: usize, id: i64, max_offsets: usize) -> ER<i64> {
        let model = self.model;
        let meta = &model.datasets[ds];
        if let DsMeta::Files { spf, .. } = meta {
            if let Some(g) = self.file_geom_within(ds, id / spf, max_offsets) {
                if let Some(off) = meta.offset_from_geom(&g, id) {
                    return Ok(off);
                }
            }
        }
        Ok(meta.sample_offset(id)?)
    }

    fn size_of(&mut self, h: &HVal) -> ER<i64> {
        let model = self.model;
        let ds = &model.datasets;
        Ok(match h {
            HVal::Sample { ds: d, id } => ds[*d].sample_size(*id)?,
            HVal::File { ds: d, file } => self.file_size(*d, *file)?,
            HVal::Chunk { ds: d, file, k } => ds[*d].chunk_size(*file, *k)?,
            HVal::Slot { ds: d, c } => ds[*d].sample_size(*c)?,
            HVal::ArrayFile { ds: d } => ds[*d].file_size(0)?,
            HVal::Unit { ds: d, file, u } => {
                let lens = self.unit_lens(*d, *file)?;
                match lens.get(*u as usize) {
                    Some(n) if *u >= 0 => *n,
                    _ => return other(format!("unit {u} outside file {file} ({} units)", lens.len())),
                }
            }
            HVal::Column { ds: d, file, u, c } => ds[*d].col_len(*file, *u, *c)?,
            HVal::Dir { .. } => return other("size of a directory"),
            HVal::Inventory { ds: d } => match ds[*d].inventory() {
                Some((_, size, _)) => size,
                None => return other(format!("dataset `{}` has no inventory", ds[*d].name())),
            },
            HVal::Object { size: Some(s), .. } => *s,
            HVal::Object { path, named, .. } => match self.own(path) {
                Some(n) => match self.size_now(named.as_ref(), path, n, self.here()) {
                    Some(n) => n,
                    None => return others_write("size of", path),
                },
                None => return other(format!("size of as_written object `{path}`: no writes recorded at this position")),
            },
        })
    }

    fn offset_of(&mut self, h: &HVal) -> ER<i64> {
        Ok(match h {
            HVal::Sample { ds, id } => self.sample_offset(*ds, *id)?,
            HVal::Slot { ds, c } => self.model.datasets[*ds].sample_offset(*c)?,
            HVal::Chunk { .. } | HVal::File { .. } | HVal::ArrayFile { .. } | HVal::Inventory { .. } => 0,
            HVal::Unit { ds, file, u } => self.unit_offset(*ds, *file, *u)?,
            HVal::Column { ds, file, u, c } => match self.unit_offset(*ds, *file, *u)?.checked_add(self.model.datasets[*ds].col_offset_in_unit(*file, *u, *c)?) {
                Some(off) => off,
                None => return other(format!("dataset `{}`: the offset of column {c} of unit {u} of file {file} overflows the 64-bit integers of the contract (2^63-1)", self.model.datasets[*ds].name())),
            },
            _ => return other(format!("offset of {h:?}")),
        })
    }

    fn unit_offset(&mut self, ds: usize, file: i64, u: i64) -> ER<i64> {
        let lens = self.unit_lens(ds, file)?;
        if u < 0 || u as usize >= lens.len() {
            return other(format!("unit {u} outside file {file} ({} units)", lens.len()));
        }
        let start = self.model.datasets[ds].data_start(file)?;
        match lens[..u as usize].iter().try_fold(start, |s, n| s.checked_add(*n)) {
            Some(off) => Ok(off),
            None => other(format!("dataset `{}`: the offset of unit {u} of file {file} overflows the 64-bit integers of the contract (2^63-1)", self.model.datasets[ds].name())),
        }
    }

    fn target(&mut self, h: &'a Handle) -> ER<Target> {
        let model = self.model;
        let ds = &model.datasets;
        let hv = self.handle(h)?;
        // (an object's name is moved, not counted again: every op of a namespace comes here)
        if let HVal::Object { ns, path, size, ints, named } = hv {
            let of = &model.namespaces[ns];
            return Ok(Target { path, size, as_written: named, seed: of.seed, entries: None, capped: false, content: of.content.map(|_| (ns, ints)) });
        }
        Ok(match &hv {
            HVal::Sample { ds: d, id } => {
                let file = self.container_of(*d, *id);
                Target { path: ds[*d].file_path(file, None)?, size: Some(self.file_size(*d, file)?), as_written: None, seed: ds[*d].dataset_seed(), entries: None, capped: false, content: None }
            }
            HVal::File { ds: d, file } | HVal::Unit { ds: d, file, .. } | HVal::Column { ds: d, file, .. } => {
                Target { path: ds[*d].file_path(*file, None)?, size: Some(self.file_size(*d, *file)?), as_written: None, seed: ds[*d].dataset_seed(), entries: None, capped: false, content: None }
            }
            HVal::Chunk { ds: d, file, k } => Target { path: ds[*d].file_path(*file, Some(*k))?, size: Some(ds[*d].chunk_size(*file, *k)?), as_written: None, seed: ds[*d].dataset_seed(), entries: None, capped: false, content: None },
            HVal::Slot { ds: d, .. } | HVal::ArrayFile { ds: d } => Target { path: ds[*d].file_path(0, None)?, size: Some(ds[*d].file_size(0)?), as_written: None, seed: ds[*d].dataset_seed(), entries: None, capped: false, content: None },
            HVal::Dir { ds: d, d: dir } => Target { path: ds[*d].dir_path(*dir)?, size: None, as_written: None, seed: ds[*d].dataset_seed(), entries: ds[*d].dir_entries(*dir), capped: false, content: None },
            HVal::Inventory { ds: d } => {
                let Some((path, size, capped)) = ds[*d].inventory() else { return other(format!("dataset `{}` has no inventory", ds[*d].name())) };
                Target { path, size: Some(size), as_written: None, seed: ds[*d].dataset_seed(), entries: None, capped, content: None }
            }
            HVal::Object { .. } => unreachable!(),
        })
    }

    // ---- statements ----

    /// Advance the walk to the next event.
    fn step(&mut self) -> ER<Option<Next<'a>>> {
        if self.pending_fork.is_some() {
            return other("the fork was not answered: call accept_fork or inline_fork before the next event");
        }
        loop {
            let Some(top) = self.stack.last_mut() else { return Ok(None) };
            match top {
                Cont::Body { nodes, i } => {
                    let nodes: &'a [Node] = nodes;
                    let at = *i;
                    if at >= nodes.len() {
                        self.stack.pop();
                        let done = self.scopes.pop().expect("a body's scope");
                        // a measured group is transparent to scope (V40): what its body bound is
                        // read after it, as a group of structure's is (that one spliced away)
                        if matches!(self.stack.last(), Some(Cont::SpanEnd)) {
                            let up = self.scopes.last_mut().expect("a measured group's enclosing scope");
                            up.bindings.extend(done.bindings);
                            up.arrays.extend(done.arrays);
                        }
                        continue;
                    }
                    *i += 1;
                    if let Some(n) = self.statement(&nodes[at])? {
                        if matches!(n, Next::Block) {
                            // the statement runs again when the lane is woken
                            if let Some(Cont::Body { i, .. }) = self.stack.last_mut() {
                                *i = at;
                            }
                        }
                        return Ok(Some(n));
                    }
                }
                Cont::Loop { body, from, step, iters, k } => {
                    if *k < *iters {
                        // wrapping is exact: the index fits (it is below `to`), only k·step may not
                        let (body, idx) = (*body, from.wrapping_add(k.wrapping_mul(*step)));
                        *k += 1;
                        self.frames.last_mut().unwrap().idx = idx;
                        self.push_body(body);
                    } else {
                        self.stack.pop();
                        self.frames.pop();
                        self.depth = self.frames.len();
                    }
                }
                Cont::Fork { body, iters, k, open, written } => {
                    if *k < *iters {
                        let (body, idx) = (*body, *k);
                        if idx > 0 {
                            self.open.clone_from(open);
                            self.written.clone_from(written);
                        }
                        *k += 1;
                        let f = self.frames.last_mut().unwrap();
                        // wrapping is exact, as in `start_sub`
                        f.idx = f.from.wrapping_add(idx.wrapping_mul(f.step));
                        self.push_body(body);
                    } else {
                        let Some(Cont::Fork { open, written, .. }) = self.stack.pop() else { unreachable!() };
                        self.open = open;
                        self.written = written;
                        self.frames.pop();
                        self.depth = self.frames.len();
                    }
                }
                Cont::PhaseEnd => {
                    self.stack.pop();
                    self.phases.pop();
                }
                Cont::Hook { name, scope, stage } => {
                    let (name, scope, stage) = (*name, *scope, *stage);
                    match stage {
                        0 => {
                            *self.stack.last_mut().unwrap() = Cont::Hook { name, scope, stage: 1 };
                            return Ok(Some(self.ctl(Control::Hook { name, scope })?.unwrap()));
                        }
                        1 => {
                            *self.stack.last_mut().unwrap() = Cont::Hook { name, scope, stage: 2 };
                            return Ok(Some(self.ctl(Control::Barrier { scope: hook_barrier(scope) })?.unwrap()));
                        }
                        _ => {
                            self.stack.pop();
                        }
                    }
                }
                Cont::SpanEnd => {
                    self.stack.pop();
                    return Ok(Some(Next::SpanEnd));
                }
                Cont::Io(_) => {
                    if let Some(n) = self.io_step()? {
                        return Ok(Some(n));
                    }
                }
                Cont::Answered { index, workers, body, from, n, k, plan, results, framed, waited, .. } => {
                    if *framed {
                        *framed = false;
                        *k += 1;
                        self.frames.pop();
                        self.depth = self.frames.len();
                        continue;
                    }
                    if *k < *n {
                        // the key's body, its index a frame of its own while it is submitted
                        let v = from.wrapping_add(*k);
                        let (index, workers, body) = (*index, *workers, *body);
                        let slot = AnswerSlot { value: v, planned: plan.as_ref().is_none_or(|p| p.binary_search(&v).is_ok()), ok: true, results: results.clone() };
                        *framed = true;
                        self.frames.push(Frame { name: index, idx: v, from: v, step: 1, iters: 1, loader: false, fork: false });
                        self.depth = self.frames.len();
                        self.pending_answer = Some(slot);
                        return Ok(Some(Next::Submit(workers, true, body)));
                    }
                    if !*waited {
                        *waited = true;
                        return Ok(Some(Next::AnswerWait));
                    }
                    let Some(Cont::Answered { bind, results, .. }) = self.stack.pop() else { unreachable!() };
                    let mut got: Vec<i64> = results.lock().unwrap().iter().filter(|(_, ok)| *ok).map(|(v, _)| *v).collect();
                    got.sort_unstable();
                    // bound where its span stands (V39): the level below the span body's
                    let n = self.scopes.len();
                    self.scopes[n.saturating_sub(2)].arrays.insert(bind, got.into_iter().map(Value::Int).collect::<Vec<_>>().into());
                }
            }
        }
    }

    /// What a walk nobody feeds answers the op just given (contract 0.34): an `answer`'s
    /// `plan`, as its first error when it matches; in an `answered` body, a key the plan lacks
    /// answers its op's first expected error; any other op succeeds.
    fn planned_answer(&self) -> Option<String> {
        if let Some(b) = &self.branch {
            return b.plan.then(|| b.errno[0].clone());
        }
        match &self.answer {
            Some(a) if !a.planned => self.pending.expect.first().cloned(),
            _ => None,
        }
    }

    /// The op just given answered `answer` (an error's name; `None` when it succeeded), one
    /// its op expects: a failed `open`'s handle issues nothing more, an `answered` body's key
    /// is absent, and an `answer` walks the body its match chooses (contract 0.34).
    fn apply_answer(&mut self, answer: Option<&str>) -> Result<()> {
        if let Some(e) = answer {
            if !self.pending.expect.iter().any(|x| x == e) {
                let path = self.pending.path.as_deref().unwrap_or("");
                bail!("{} {path}: answered {e}, which it does not expect", self.pending.kind.name());
            }
            if self.pending.kind == OpKind::Open {
                if let Some(p) = self.pending.path.clone() {
                    self.open.remove(&p);
                    self.failed.insert(p);
                }
            }
            if let Some(a) = &mut self.answer {
                a.ok = false;
            }
        }
        if let Some(b) = self.branch.take() {
            let hit = answer.is_some_and(|e| b.errno.iter().any(|x| x == e));
            self.push_body(if hit { b.then } else { b.otherwise });
        }
        Ok(())
    }

    fn statement(&mut self, node: &'a Node) -> ER<Option<Next<'a>>> {
        match node {
            Node::Let { name, value } => {
                let v = self.exprlike(value)?;
                if self.model.ast.prev_names.get().is_some_and(|p| p.contains(name.as_str())) {
                    self.keep_for_prev(value, v.clone());
                }
                let level = self.scopes.last_mut().unwrap();
                level.bindings.insert(name.as_str(), Binding { value: v, body: level.body, def: value, walked: false });
                Ok(None)
            }
            Node::Timeline { name, caches, resources, workers, order, keyed, window, body } => {
                if self.tl.is_some() {
                    return other(format!("timeline `{name}` inside a timeline (V30)"));
                }
                // its window (contract 0.37): the lanes start at -H, and a measured group is
                // judged when its demand-clock start lies in [W, W + M]
                let (history, judged) = match window {
                    Some(w) => {
                        let h = match &w.history {
                            Some(e) => self.expr(e)?.as_int()?,
                            None => 0,
                        };
                        let (a, m) = (self.expr(&w.warmup)?.as_int()?, self.expr(&w.measured)?.as_int()?);
                        if h < 0 || a < 0 || m < 0 {
                            return other(format!("timeline `{name}`: window history {h}, warmup {a}, measured {m}; none may be negative"));
                        }
                        (h, Some((a, a.checked_add(m).ok_or_else(|| anyhow!("timeline `{name}`: a window past 2^63-1 ns"))?)))
                    }
                    None => (0, None),
                };
                // a run walks the history in memory at its start, each op planned before zero
                // done at its planned time and never issued, from the state at time zero
                // `aeiou datagen` made (brief item 59, stage 5 of item 83 (i)'s build)
                let mut tiers = HashMap::default();
                let mut evict = Vec::new();
                let mut members = HashMap::default();
                let mut idx = 0i64;
                for t in caches {
                    let count = match &t.count {
                        Some(e) => self.expr(e)?.as_int()?,
                        None => 1,
                    };
                    if count < 0 {
                        return other(format!("cache `{}`: count {count}", t.name));
                    }
                    if count > MAX_MEMBERS {
                        return other(members_past("cache", &t.name, count));
                    }
                    members.insert((t.name.as_str(), "", 0), count);
                    for m in 0..count {
                    let capacity = match &t.capacity {
                        Some(e) => {
                            let n = self.expr(e)?.as_int()?;
                            if n < 0 {
                                return other(format!("cache `{}`: capacity {n}", t.name));
                            }
                            Some(n)
                        }
                        None => None,
                    };
                    let timed = match &t.evict {
                        Some(ev) => {
                            let every = self.expr(&ev.every)?.as_int()?;
                            if every <= 0 {
                                return other(format!("cache `{}`: evict every {every} ns, not positive", t.name));
                            }
                            // its ticks at k × every, the first past -H
                            Some((ev, every, (-history).div_euclid(every) * every + every))
                        }
                        None => None,
                    };
                    // a victim whose body runs a `keep` stays (contract 0.34)
                    let keeps = t.on_evict.as_ref().is_some_and(|oe| crate::ast::any_node(&oe.body, &|n| matches!(n, Node::Keep { .. })));
                    let body = match &t.on_evict {
                        Some(oe) => {
                            let lanes = self.expr(&oe.lanes)?.as_int()?;
                            if lanes <= 0 {
                                return other(format!("cache `{}`: on_evict lanes {lanes}, not positive", t.name));
                            }
                            let mut snap = Self::snapshot_of(self.model, self.template, self.actor, self.actor_count, &self.frames, &self.scopes, &self.phases, &self.open, &self.written, self.at_shared(), &oe.body);
                            lane_files(&mut snap.open, OpenedBy::Actor);
                            Some((snap, lanes))
                        }
                        None => None,
                    };
                    if timed.is_some() || body.is_some() {
                        evict.push(((t.name.as_str(), "", m), EvictLanes { idx, timed, body, batches: 0 }));
                    }
                    idx += 1;
                    let tier = Tier {
                        capacity,
                        bytes: t.unit == CacheUnit::Bytes,
                        full: t.full,
                        order: t.order.as_deref(),
                        timed: t.evict.is_some(),
                        on_evict: t.on_evict.is_some(),
                        keep: keeps,
                        aside: HashMap::default(),
                        used: 0,
                        unheld: 0,
                        stamp: 0,
                        entries: HashMap::default(),
                        victims: Default::default(),
                    };
                    tiers.insert((t.name.as_str(), "", m), tier);
                    }
                }
                let mut res = HashMap::default();
                for r in resources {
                    let n = self.expr(&r.capacity)?.as_int()?;
                    if n < 0 {
                        return other(format!("resource `{}`: capacity {n}", r.name));
                    }
                    let count = match &r.count {
                        Some(e) => self.expr(e)?.as_int()?,
                        None => 1,
                    };
                    if count < 0 {
                        return other(format!("resource `{}`: count {count}", r.name));
                    }
                    if count > MAX_MEMBERS {
                        return other(members_past("resource", &r.name, count));
                    }
                    members.insert(("", r.name.as_str(), 0), count);
                    for m in 0..count {
                        res.insert((r.name.as_str(), m), Res { capacity: n, used: 0 });
                    }
                }
                let mut wk = Vec::with_capacity(workers.len());
                for w in workers {
                    let lanes = self.expr(&w.lanes)?.as_int()?;
                    if lanes <= 0 {
                        return other(format!("workers `{}`: lanes {lanes}, not positive", w.name));
                    }
                    let staging = self.expr(&w.staging)?.as_int()?;
                    if staging <= 0 {
                        return other(format!("workers `{}`: staging {staging}, not positive", w.name));
                    }
                    wk.push((w.name.as_str(), lanes, staging, 0));
                }
                let shared = Arc::new(Mutex::new(TlShared { name, entries: HashMap::default(), tiers, resources: res, members, waiters: HashMap::default(), wake: Vec::new(), evicted: Vec::new(), demand: (0, 0), judged, groups: BTreeMap::new(), tally: Tally::default(), w_taken: false }));
                let lane_keys = (*keyed == crate::ast::TlKeyed::Lanes).then_some(self.scopes.len());
                let mut snap = Self::snapshot_of(self.model, self.template, self.actor, self.actor_count, &self.frames, &self.scopes, &self.phases, &self.open, &self.written, self.at_shared(), body);
                lane_files(&mut snap.open, OpenedBy::Actor);
                let eval = evict.iter().any(|(_, e)| e.timed.is_some()).then(|| Box::new(Vm::resume(snap.clone())));
                let mut main = Vm::resume(snap);
                main.tl = Some(shared.clone());
                main.lane_keys = lane_keys;
                main.clock = -history;
                main.dclock = -history;
                main.push_body(body);
                let mut run = TlRun { shared, lane_keys, lanes: vec![Lane { vm: Some(Box::new(main)), key: Vec::new(), parent: None, forks: 0, wait: 0, until: 0, duntil: 0, parked: false, flight: false, span_parent: None, bodies: Vec::new(), span_wait: false, class: 1, exec: (1, 0, 0), joined: None, ended: None }], heap: BinaryHeap::new(), seq: 0, cur: None, notes: self.notes.clone(), evict, eval, workers: wk,
                    fed: *order == crate::ast::TlOrder::Run && !matches!(self.order_src, OrderSrc::None), w: -history, await_feed: None, flights: 0, waiting: None, chains: HashMap::default(), names: Names::default() };
                run.ready(0);
                self.tlrun = Some(Box::new(run));
                Ok(Some(Next::Timeline))
            }
            Node::Count { name, n } => {
                let Some(tl) = self.tl.clone() else { return other("count: outside a timeline (V44)") };
                let n = self.expr(n)?.as_int()?;
                if n < 0 {
                    return other(format!("count {name}: {n}, below zero"));
                }
                // from time zero on, and apart where the lane's demand clock is in the judged window
                if self.clock >= 0 {
                    let mut g = tl.lock().unwrap();
                    let judged = g.judged.map_or(true, |(a, b)| (a..=b).contains(&self.dclock));
                    let c = g.tally.counts.entry(name.clone()).or_default();
                    // `judged` is a part of `total`
                    c.total = c.total.checked_add(n).ok_or_else(|| anyhow!("count {name}: its sum passes 2^63-1"))?;
                    if judged {
                        c.judged += n;
                    }
                }
                Ok(None)
            }
            Node::Demand { values } => {
                let Some(tl) = self.tl.clone() else { return other("demand: outside a timeline, where no order follows the run (V37)") };
                let mut got = Vec::with_capacity(values.len());
                for (k, e) in values {
                    got.push((k.as_str(), self.expr(e)?.as_int()?));
                }
                let indices: Vec<i64> = self.frames.iter().map(|f| f.idx).collect();
                let h = demand_hash(self.key_actor(), &indices, &got);
                let mut g = tl.lock().unwrap();
                g.demand = (g.demand.0.wrapping_add(h), g.demand.1 + 1);
                Ok(None)
            }
            Node::Publish { timeline, group, values } => {
                let tl = self.timeline(timeline, "publish")?;
                let group = self.group(group.as_ref())?;
                let mut got = Vec::with_capacity(values.len());
                for (k, e) in values {
                    got.push((k.as_str(), self.expr(e)?));
                }
                tl.lock().unwrap().entries.entry(group).or_default().push((self.clock, got));
                Ok(None)
            }
            Node::Holds { cache, index, keys, bind } => {
                let ks = self.keys(keys, "holds")?;
                let m = self.member(index)?;
                let tl = self.cache_of(cache, "holds")?;
                let g = tl.lock().unwrap();
                Self::in_members(&g, (cache.as_str(), "", m), "cache", cache)?;
                let Some(t) = g.tiers.get(&(cache.as_str(), "", m)) else {
                    return other(format!("holds: no timeline declares cache `{cache}` around it (V33)"));
                };
                // the range's indices ascend, so the array does
                let held: Vec<Value> = ks.iter().filter(|(k, _)| t.entries.contains_key(k)).map(|(_, pos)| Value::Int(*pos)).collect();
                drop(g);
                self.scopes.last_mut().unwrap().arrays.insert(bind.as_str(), Arc::from(held));
                Ok(None)
            }
            Node::Set { bind, op, of } => {
                let mut sets = Vec::with_capacity(of.len());
                for a in of {
                    sets.push(self.set_of(a, "set")?);
                }
                let Some((first, rest)) = sets.split_first() else {
                    return other("set: `of` names no array (V33)");
                };
                let got: Vec<i64> = match op.as_str() {
                    "union" => {
                        let mut all: Vec<i64> = sets.concat();
                        all.sort_unstable();
                        all.dedup();
                        all
                    }
                    "intersect" => first.iter().copied().filter(|x| rest.iter().all(|s| s.binary_search(x).is_ok())).collect(),
                    "minus" => first.iter().copied().filter(|x| rest.iter().all(|s| s.binary_search(x).is_err())).collect(),
                    _ => return other(format!("set: `op` `{op}` is not `union`, `intersect`, or `minus` (V33)")),
                };
                self.scopes.last_mut().unwrap().arrays.insert(bind.as_str(), got.into_iter().map(Value::Int).collect::<Vec<_>>().into());
                Ok(None)
            }
            Node::Touch { cache, index, keys } => {
                let ks = self.keys(keys, "touch")?;
                let m = self.member(index)?;
                let tl = self.cache_of(cache, "touch")?;
                let mut guard = tl.lock().unwrap();
                Self::in_members(&guard, (cache.as_str(), "", m), "cache", cache)?;
                let Some(t) = guard.tiers.get_mut(&(cache.as_str(), "", m)) else {
                    return other(format!("touch: no timeline declares cache `{cache}` around it (V33)"));
                };
                // one event for the statement: `pos` orders the keys it touches
                t.stamp += 1;
                let now = t.stamp;
                let mut seen = std::collections::HashSet::new();
                for &(k, pos) in &ks {
                    if !seen.insert(k) {
                        continue;
                    }
                    let Some(e) = t.entries.get_mut(&k) else { continue };
                    e.touched = now;
                    e.hits += 1;
                    e.pos = pos;
                    if e.holds == 0 {
                        if let Some(old) = e.ord.take() {
                            t.victims.remove(&old);
                            let o = (self.order_of(t.order.expect("an entry in the victim order has an order"), e.attrs())?, e.stored as u64, e.pos, k);
                            t.victims.insert(o.clone(), k);
                            e.ord = Some(o);
                        }
                    }
                }
                Ok(None)
            }
            Node::Store { cache, index, keys, size, present, hold, found, taken } => {
                let ks = self.keys(keys, "store")?;
                let m = self.member(index)?;
                let size = match size {
                    Some(e) => self.expr(e)?.as_int()?,
                    None => 1,
                };
                if size < 0 {
                    return other(format!("store: size {size}"));
                }
                let tl = self.cache_of(cache, "store")?;
                if let Some(h) = hold {
                    self.not_held(h, "store")?;
                }
                let mut guard = tl.lock().unwrap();
                let g = &mut *guard;
                let w: Waitable<'a> = (cache.as_str(), "", m);
                Self::in_members(g, w, "cache", cache)?;
                let Some(t) = g.tiers.get_mut(&w) else {
                    return other(format!("store: no timeline declares cache `{cache}` around it (V33)"));
                };
                let unit = if t.bytes { size } else { 1 };
                // the keys once each, at the index each first comes at
                let mut seen = std::collections::HashSet::with_capacity(ks.len());
                let uniq: Vec<(i64, i64)> = ks.iter().filter(|(k, _)| seen.insert(*k)).copied().collect();
                // the leading runs are counted only for a binding that reads them
                let before = if found.is_some() { ks.iter().take_while(|(k, _)| t.entries.contains_key(k)).count() } else { 0 };
                if *present == Present::Touch {
                    if let (Some(cap), Full::Wait | Full::Fail) = (t.capacity, t.full) {
                        // the whole store fits, or it waits (or fails) before it changes anything
                        let mut new = 0i128;
                        let mut found_unheld = 0i64;
                        let mut found = 0i128;
                        for (k, _) in &uniq {
                            match t.entries.get(k) {
                                None => new += 1,
                                Some(e) => {
                                    found += e.size as i128;
                                    if e.holds == 0 && t.order.is_some() {
                                        found_unheld += e.size;
                                    }
                                }
                            }
                        }
                        let need = new * unit as i128;
                        let cap = cap as i128;
                        let free = cap - t.used as i128 + if t.order.is_some() && !t.timed { (t.unheld - found_unheld) as i128 } else { 0 };
                        let waiting = g.waiters.get(&w).is_some_and(|q| q.front().is_some_and(|&l| l != self.lane));
                        // the lookup touches every entry it finds and stores the rest in one event, and
                        // never evicts what it found, so all of it is in the cache at once: past the
                        // capacity, no release makes the room (counting the new alone, it waited forever)
                        if need + found > cap {
                            return other(format!("store: {} entries in cache `{cache}` at once, {need} of them new, past its capacity {cap}: it can never fit", need + found));
                        }
                        if need > free || (waiting && t.full == Full::Wait) {
                            if t.full == Full::Fail {
                                return other(format!("store: cache `{cache}` is full: {need} more past its capacity {cap} (full: fail)"));
                            }
                            let q = g.waiters.entry(w).or_default();
                            if !q.contains(&self.lane) {
                                q.push_back(self.lane);
                            }
                            return Ok(Some(Next::Block));
                        }
                        let q = g.waiters.entry(w).or_default();
                        if q.front() == Some(&self.lane) {
                            q.pop_front();
                            if !q.is_empty() {
                                g.wake.push((w, self.clock));
                            }
                        }
                    }
                }
                let t = g.tiers.get_mut(&w).unwrap();
                // one event for the statement: `pos` orders the keys it touches and stores
                t.stamp += 1;
                let now = t.stamp;
                let mut gone = Vec::new();
                let mut took = Vec::new();
                let mut held = Vec::new();
                let mut touched = std::collections::HashSet::new();
                if *present == Present::Touch {
                    // the keys held first, touched (and held, out of the victim order) before
                    // any room is made, so a store never evicts what it found
                    for &(k, pos) in &uniq {
                        let Some(e) = t.entries.get_mut(&k) else { continue };
                        touched.insert(k);
                        e.touched = now;
                        e.hits += 1;
                        e.pos = pos;
                        if e.holds == 0 {
                            if let Some(old) = e.ord.take() {
                                t.victims.remove(&old);
                                if hold.is_some() {
                                    t.unheld -= e.size;
                                } else {
                                    let o = (self.order_of(t.order.expect("an entry in the victim order has an order"), e.attrs())?, e.stored as u64, e.pos, k);
                                    t.victims.insert(o.clone(), k);
                                    e.ord = Some(o);
                                }
                            }
                        }
                        if hold.is_some() {
                            e.holds += 1;
                            held.push(k);
                        }
                    }
                }
                for &(k, pos) in &uniq {
                    if touched.contains(&k) {
                        continue;
                    }
                    if t.entries.contains_key(&k) {
                        continue;
                    }
                    if let Some(cap) = t.capacity {
                        if !Self::make_room(t, unit, cap, &mut gone) {
                            match (*present, t.full) {
                                (Present::Touch, Full::Skip) => continue,
                                (Present::Touch, _) => return other(format!("store: cache `{cache}` found no room it had counted")),
                                (_, Full::Fail) => return other(format!("store: cache `{cache}` is full: past its capacity {cap} (full: fail)")),
                                _ => continue,
                            }
                        }
                    }
                    let used = t.used.checked_add(unit).ok_or_else(|| anyhow!("store: cache `{cache}` holds more than 2^63-1 bytes"))?;
                    let mut e = Ent { size: unit, stored: now, touched: now, freed: now, hits: 0, pos, holds: 0, ord: None };
                    if hold.is_some() {
                        e.holds = 1;
                        held.push(k);
                    } else if let Some(order) = t.order {
                        let o = (self.order_of(order, e.attrs())?, e.stored as u64, e.pos, k);
                        t.victims.insert(o.clone(), k);
                        t.unheld += unit;
                        e.ord = Some(o);
                    }
                    t.used = used;
                    t.entries.insert(k, e);
                    took.push(Value::Int(pos));
                }
                if t.on_evict && !gone.is_empty() {
                    g.evicted.push((w, self.clock, gone));
                }
                drop(guard);
                if let Some(h) = hold {
                    self.holds.push((h.as_str(), Hold::Tier { cache: cache.as_str(), member: m, keys: held }));
                }
                let level = self.scopes.last_mut().unwrap();
                if let Some(b) = found {
                    level.bindings.insert(b.as_str(), Binding { value: Value::Int(before as i64), body: level.body, def: &LOOKUP_DEF, walked: true });
                }
                if let Some(a) = taken {
                    level.arrays.insert(a.as_str(), Arc::from(took));
                }
                Ok(None)
            }
            Node::Acquire { resource, index, n, hold } => {
                let m = self.member(index)?;
                let n = self.expr(n)?.as_int()?;
                if n < 0 {
                    return other(format!("acquire: {n} units of resource `{resource}`"));
                }
                self.not_held(hold, "acquire")?;
                let Some(tl) = self.tl.clone() else {
                    return other(format!("acquire: no timeline declares resource `{resource}` around it (V34)"));
                };
                let mut g = tl.lock().unwrap();
                let w: Waitable<'a> = ("", resource.as_str(), m);
                Self::in_members(&g, w, "resource", resource)?;
                let waiting = g.waiters.get(&w).is_some_and(|q| q.front().is_some_and(|&l| l != self.lane));
                let Some(r) = g.resources.get_mut(&(resource.as_str(), m)) else {
                    return other(format!("acquire: no timeline declares resource `{resource}` around it (V34)"));
                };
                if n > r.capacity {
                    return other(format!("acquire: {n} units of resource `{resource}`, past its capacity {}, can never be held", r.capacity));
                }
                if waiting || r.used > r.capacity - n {
                    let q = g.waiters.entry(w).or_default();
                    if !q.contains(&self.lane) {
                        q.push_back(self.lane);
                    }
                    return Ok(Some(Next::Block));
                }
                r.used += n;
                let q = g.waiters.entry(w).or_default();
                if q.front() == Some(&self.lane) {
                    q.pop_front();
                    if !q.is_empty() {
                        g.wake.push((w, self.clock));
                    }
                }
                drop(g);
                self.holds.push((hold.as_str(), Hold::Resource { name: resource.as_str(), member: m, n }));
                Ok(None)
            }
            Node::Release { hold } => {
                let Some(i) = self.holds.iter().position(|(h, _)| *h == hold.as_str()) else {
                    return other(format!("release: this lane holds no `{hold}` (V34)"));
                };
                let (_, h) = self.holds.remove(i);
                let tl = self.tl.clone().expect("a lane holds only in a timeline");
                let mut g = tl.lock().unwrap();
                match h {
                    Hold::Resource { name, member, n } => {
                        g.resources.get_mut(&(name, member)).expect("a held resource is declared").used -= n;
                        g.wake.push((("", name, member), self.clock));
                    }
                    Hold::Tier { cache, member, keys } => {
                        let t = g.tiers.get_mut(&(cache, "", member)).expect("a held cache is declared");
                        t.stamp += 1;
                        let now = t.stamp;
                        for k in keys {
                            let e = t.entries.get_mut(&k).expect("a held entry is never evicted");
                            e.holds -= 1;
                            if e.holds == 0 {
                                e.freed = now;
                                if let Some(order) = t.order {
                                    let o = (self.order_of(order, e.attrs())?, e.stored as u64, e.pos, k);
                                    t.victims.insert(o.clone(), k);
                                    t.unheld += e.size;
                                    e.ord = Some(o);
                                }
                            }
                        }
                        g.wake.push(((cache, "", member), self.clock));
                    }
                }
                Ok(None)
            }
            Node::Array { name, count, index, value } => {
                let n = self.expr(count)?.as_int()?;
                if n < 0 {
                    return other(format!("array `{name}`: count {n}"));
                }
                if n > MAX_ITEMS {
                    return other(array_past(name, n));
                }
                self.frames.push(Frame { name: index, idx: 0, from: 0, step: 1, iters: n, loader: false, fork: false });
                self.depth = self.frames.len();
                let mut got = Vec::with_capacity(n as usize);
                let mut r = Ok(());
                for k in 0..n {
                    self.frames.last_mut().unwrap().idx = k;
                    match self.expr(value) {
                        Ok(v) => got.push(v),
                        Err(e) => {
                            r = Err(e);
                            break;
                        }
                    }
                }
                self.frames.pop();
                self.depth = self.frames.len();
                r?;
                self.scopes.last_mut().unwrap().arrays.insert(name.as_str(), Arc::from(got));
                Ok(None)
            }
            Node::Loop { index, from, to, step, body } => {
                let from = match from {
                    Some(e) => self.expr(e)?.as_int()?,
                    None => 0,
                };
                let to = self.expr(to)?.as_int()?;
                let step = match step {
                    Some(e) => self.expr(e)?.as_int()?,
                    None => 1,
                };
                if step <= 0 {
                    return other(format!("loop `{index}`: step {step} must be positive"));
                }
                // in 128 bits: `to - from` passes 2^63 when the bounds have opposite signs
                let iters = if to > from {
                    match i64::try_from((to as i128 - from as i128 + step as i128 - 1) / step as i128) {
                        Ok(n) => n,
                        Err(_) => return other(format!("loop `{index}`: from {from} to {to} by {step} is more than 2^63-1 iterations")),
                    }
                } else {
                    0
                };
                self.push_loop(index, from, step, if self.once { iters.min(1) } else { iters }, false, body);
                Ok(None)
            }
            Node::Parallel { index, width, from, step, join, body } => {
                let width = self.expr(width)?.as_int()?;
                if width < 0 {
                    return other(format!("parallel `{index}`: width {width}"));
                }
                if width > MAX_MEMBERS && self.tl.is_some() {
                    return other(lanes_past(index, width));
                }
                // its index's values, `from + step × k` (contract 0.31)
                let from = match from {
                    Some(e) => self.expr(e)?.as_int()?,
                    None => 0,
                };
                let step = match step {
                    Some(e) => self.expr(e)?.as_int()?,
                    None => 1,
                };
                if step <= 0 {
                    return other(format!("parallel `{index}`: step {step}, not positive"));
                }
                let join = join.unwrap_or(true);
                if !join && self.tl.is_none() {
                    return other(format!("parallel `{index}`: not joined outside a timeline (V30)"));
                }
                self.pending_fork = Some(PendingFork { index, width, from, step, loader: false, join, body });
                Ok(Some(Next::Fork(ForkKind::Parallel { index, width })))
            }
            Node::Loader { name, index, workers, prefetch, batches, ordered, body } => {
                let workers = self.expr(workers)?.as_int()?;
                let prefetch = self.expr(prefetch)?.as_int()?;
                let batches = self.expr(batches)?.as_int()?;
                if workers < 1 || prefetch < 0 || batches < 0 {
                    return other(format!("loader: workers {workers}, prefetch {prefetch}, batches {batches}"));
                }
                self.pending_fork = Some(PendingFork { index, width: batches, from: 0, step: 1, loader: true, join: true, body });
                Ok(Some(Next::Fork(ForkKind::Loader { name, index, workers, prefetch, batches, ordered: ordered.unwrap_or(true) })))
            }
            Node::Channel { name, capacity, ordered } => {
                let capacity = self.expr(capacity)?.as_int()?;
                self.ctl(Control::Channel { name, capacity, ordered: ordered.unwrap_or(true) })
            }
            Node::Put { channel, seq } => {
                let seq = self.expr(seq)?.as_int()?;
                self.ctl(Control::Put { channel, seq })
            }
            Node::Take { channel } => self.ctl(Control::Take { channel }),
            Node::Barrier { scope } => self.ctl(Control::Barrier { scope }),
            // a callout of a host or the run stands between two barriers of its scope: every
            // instance has come to it before it runs, and none goes on until it has ended
            Node::Hook { name, scope } => match scope {
                crate::ast::HookScope::Instance => self.ctl(Control::Hook { name, scope: *scope }),
                _ => {
                    self.stack.push(Cont::Hook { name, scope: *scope, stage: 0 });
                    self.ctl(Control::Barrier { scope: hook_barrier(*scope) })
                }
            },
            Node::Emit { name, value, reduce, instant, .. } => {
                let value = self.expr(value)?.as_int()?;
                self.ctl(Control::Emit { name, value, reduce: *reduce, instant: *instant })
            }
            Node::Compute { ns, recompute } => {
                let ns = self.expr(ns)?.as_int()?;
                let re = match recompute {
                    Some(r) => {
                        if self.tl.is_none() {
                            return other("recompute: outside a timeline, where no clock is the demand's (V41)");
                        }
                        let r = self.expr(r)?.as_int()?;
                        if r < 0 {
                            return other(format!("compute: recompute {r}, a negative time"));
                        }
                        r
                    }
                    None => 0,
                };
                let Some(all) = ns.checked_add(re) else {
                    return other(format!("compute: {ns} ns and a recompute of {re} pass 2^63-1"));
                };
                self.compute_demand = ns;
                self.ctl(Control::Compute { ns: all })
            }
            Node::Cond { test, then, otherwise } => {
                if self.expr(test)?.as_bool()? {
                    self.push_body(then);
                } else if let Some(b) = otherwise {
                    self.push_body(b);
                }
                Ok(None)
            }
            Node::Submit { workers, join, body } => {
                if self.tl.is_none() {
                    return other("submit: outside a timeline (V36)");
                }
                Ok(Some(Next::Submit(workers, *join, body)))
            }
            Node::Answered { index, from, count, workers, plan, bind, body } => {
                if self.tl.is_none() {
                    return other("answered: outside a timeline (V39)");
                }
                let from = match from {
                    Some(e) => self.expr(e)?.as_int()?,
                    None => 0,
                };
                let n = not_negative("answered: count", self.expr(count)?.as_int()?)?;
                let plan = match plan {
                    Some(p) => Some(Arc::new(self.set_of(p, "answered")?)),
                    None => None,
                };
                self.stack.push(Cont::Answered { index, workers, body, bind, from, n, k: 0, plan, results: Arc::new(Mutex::new(Vec::new())), framed: false, waited: false });
                Ok(None)
            }
            Node::Keep {} => match &mut self.keep {
                Some(k) => {
                    k.kept = true;
                    Ok(None)
                }
                None => other("keep: outside a cache's `on_evict` body (V39)"),
            },
            Node::Answer { op, on, plan, then, otherwise } => {
                if self.tl.is_none() {
                    return other("answer: outside a timeline (V39)");
                }
                let plan = self.expr(plan)?.as_bool()?;
                self.branch = Some(Branch { errno: &on.errno, then, otherwise, plan });
                let next = self.op(op)?;
                if next.is_none() {
                    // an op on a handle whose open failed issues nothing: no answer to match
                    let b = self.branch.take().expect("the branch just set");
                    self.push_body(b.otherwise);
                }
                Ok(next)
            }
            Node::Span { name, staging, key, close, body } => {
                // the plan walks its body where it stands; its begin and end are marked for the
                // run, which measures D over it: in a timeline's lane from its launch, outside
                // one (contract 0.24) from this instant
                let keyed = match (key, close) {
                    (Some(k), Some(c)) => Some((self.expr(k)?.as_int()?, self.expr(c)?.as_bool()?)),
                    _ => None,
                };
                self.stack.push(Cont::SpanEnd);
                self.push_body(body);
                Ok(Some(Next::SpanBegin(name, staging.as_deref(), keyed)))
            }
            Node::Phase { name, body } => {
                let label: Arc<str> = match self.expr(name)? {
                    Value::Str(s) => s,
                    Value::Int(n) => Arc::from(n.to_string()),
                    v => return other(format!("phase name is {}", v.kind())),
                };
                self.phases.push(label);
                self.stack.push(Cont::PhaseEnd);
                self.push_body(body);
                Ok(None)
            }
            Node::Trace { file, .. } => match self.model.traces.get(file.as_str()) {
                Some(t) => {
                    self.fill_indices();
                    Ok(Some(Next::Trace(t.clone())))
                }
                None => other(format!("trace `{file}`: not loaded (a document loaded from text has no directory to find it in)")),
            },
            _ => self.op(node),
        }
    }

    /// Namespace `ns`'s content as this instance makes it (contract 0.41, V48), at least `len`
    /// bytes rounded up to a word: word i, little-endian, is the content's `word` at `word` = i.
    /// Made once, and again only for a longer write, twice as long.
    /// A content that reads the written object's fields (contract 0.42) is made with `ints`, the
    /// object's integer fields, bound, and kept only for the next write of the same values.
    fn content(&mut self, ns: usize, len: i64, ints: Option<&Arc<[i64]>>) -> ER<Arc<[u8]>> {
        // such a write fails in the run, whatever the storage: said before its bytes are made
        if let Some(e) = crate::run::over_one_call(OpKind::Write, len) {
            return other(e);
        }
        let need = (len.max(0) as usize).div_ceil(8) * 8;
        let same = |kept: &Option<Arc<[i64]>>| kept.as_deref() == ints.map(|x| &**x);
        if let Some((_, c)) = self.contents.get(&ns).filter(|(k, c)| same(k) && c.len() >= need) {
            return Ok(c.clone());
        }
        let have = self.contents.get(&ns).filter(|(k, _)| same(k)).map_or(0, |(_, c)| c.len());
        let make = need.max(have * 2);
        let model = self.model;
        let meta = &model.namespaces[ns];
        let word = meta.content.expect("a content namespace's");
        let saved = match ints {
            Some(v) => {
                let names = meta.fields.iter().filter(|(_, t)| **t == FieldType::Int).map(|(n, _)| n.as_str());
                self.fields.replace(names.zip(v.iter()).map(|(n, x)| (n, Value::Int(*x))).collect())
            }
            None => self.fields.take(),
        };
        let r = self.make_content(ns, word, make, ints);
        self.fields = saved;
        r
    }

    fn make_content(&mut self, ns: usize, word: &'a Expr, make: usize, ints: Option<&Arc<[i64]>>) -> ER<Arc<[u8]>> {
        let key = ints.cloned();
        let mut buf = Vec::with_capacity(make);
        // `base + k · word` (IOR's words) made by a loop, every word as the interpreter makes it;
        // anything else, or a word past i64, by the interpreter a word at a time (A4)
        let outer = self.word;
        self.word = 0;
        let affine = affine_in_word(word, &mut |x| Ok(self.expr(x)?.as_int()?));
        self.word = outer;
        if let Ok(Some((base, k))) = affine {
            let n = (make / 8) as i64;
            // the words run from base to base + k · (n - 1), so the last in range is every one
            if k.checked_mul(n - 1).and_then(|x| x.checked_add(base)).is_some() {
                for i in 0..n {
                    buf.extend_from_slice(&(base + k * i).to_le_bytes());
                }
                let c: Arc<[u8]> = buf.into();
                self.contents.insert(ns, (key, c.clone()));
                return Ok(c);
            }
        }
        for i in 0..make / 8 {
            self.word = i as i64;
            buf.extend_from_slice(&self.expr(word)?.as_int()?.to_le_bytes());
        }
        self.word = outer;
        let c: Arc<[u8]> = buf.into();
        self.contents.insert(ns, (key, c.clone()));
        Ok(c)
    }

    /// One op of the `read`/`write` statement on top of the stack, or finish it.
    fn io_step(&mut self) -> ER<Option<Next<'a>>> {
        let Some(Cont::Io(io)) = self.stack.last_mut() else { unreachable!("io_step without an Io on the stack") };
        let (kind, len) = (io.kind, io.len);
        let next = match &mut io.left {
            Left::Count(n) if *n > 0 => {
                *n -= 1;
                let bytes = if kind == OpKind::Read { expected(io.size, io.off, len) } else { len };
                let off = io.off;
                past_end(kind, off, len)?;
                io.off = off + bytes;
                Some((off, bytes))
            }
            Left::Count(_) => None,
            Left::UntilEof { size, tail_done } => {
                if *tail_done {
                    None
                } else if io.off < *size {
                    let bytes = (*size - io.off).min(len);
                    let off = io.off;
                    io.off += bytes;
                    Some((off, bytes))
                } else {
                    *tail_done = true;
                    Some((io.off, 0))
                }
            }
        };
        let Some((off, bytes)) = next else {
            let Some(Cont::Io(io)) = self.stack.pop() else { unreachable!() };
            let st = self.open.get_mut(&io.path).unwrap();
            match io.kind {
                OpKind::Write if io.len > 0 => st.wrote_to(io.off, io.positioned),
                OpKind::Write => {} // no byte moved: nor did the position
                _ if !io.positioned => st.pos = io.off,
                _ => {}
            }
            return Ok(None);
        };
        let (seed, expect, positioned, as_written, capped, content) = (io.seed, io.expect, io.positioned, io.as_written.clone(), io.capped, io.content.clone());
        if kind == OpKind::Write && as_written.is_some() {
            let path = io.path.clone();
            self.add_written(path, off, len);
        }
        self.set_pending(Pending { kind, path: None, path2: None, offset: off, len, bytes, aux: 0, expect, positioned, seed, capped, content });
        Ok(Some(Next::Op))
    }

    fn fill_indices(&mut self) {
        self.indices_buf.clear();
        self.indices_buf.extend(self.frames.iter().map(|f| f.idx));
    }

    fn ctl(&mut self, c: Control<'a>) -> ER<Option<Next<'a>>> {
        self.fill_indices();
        Ok(Some(Next::Control(c)))
    }

    fn set_pending(&mut self, p: Pending<'a>) {
        self.fill_indices();
        self.pending = p;
    }

    #[allow(clippy::too_many_arguments)]
    fn emit(&mut self, kind: OpKind, t: Target, path2: Option<Arc<str>>, offset: i64, len: i64, bytes: i64, aux: u64, expect: &'a Expect, positioned: bool) -> ER<Option<Next<'a>>> {
        let capped = t.capped && kind == OpKind::Read;
        let content = match t.content {
            Some((ns, ints)) if kind == OpKind::Write => Some(self.content(ns, len, ints.as_ref())?),
            _ => None,
        };
        self.set_pending(Pending { kind, path: Some(t.path), path2, offset, len, bytes, aux, expect: expect.as_deref().unwrap_or(&[]), positioned, seed: t.seed, capped, content });
        Ok(Some(Next::Op))
    }

    /// The end of this walk's own furthest write to an `as_written` object.
    fn own(&self, path: &str) -> Option<i64> {
        self.written.get(path).filter(|w| !w.gone).map(|w| w.end)
    }

    /// The object's size is `end` from this statement on, whatever wrote it.
    fn set_written(&mut self, path: &Arc<str>, end: i64, node: &Node) {
        let cut = Some(Arc::new((self.model.writers.at(node), self.around())));
        self.written.insert(path.clone(), Own { end, cut, gone: false });
    }

    /// The object's name is taken away here: what other walks wrote to it by now is of no file
    /// made there again. Remembered only where one did, and of so many names (`GONE`).
    fn take_away(&mut self, o: Option<&Named>, path: &Arc<str>, node: &Node) {
        let at = self.model.writers.at(node);
        let others = o.filter(|o| self.model.writers.shared(o.ns)).is_some_and(|o| {
            // (what an earlier cut hides is hidden by this one too)
            self.written.get(path).is_some_and(|w| w.cut.is_some()) || {
                let size = self.judged_size(o, path, 0, at);
                size.unsure || size.end != Some(0)
            }
        });
        if !others {
            self.written.remove(path);
            return;
        }
        if self.gone >= GONE {
            self.written.retain(|_, w| !w.gone);
            self.gone = 0;
        }
        self.gone += 1;
        self.set_written(path, 0, node);
        self.written.get_mut(path).unwrap().gone = true;
    }

    /// The loops and lanes around this statement, at their values.
    fn around(&self) -> Vec<(&'a str, i64)> {
        self.frames.iter().map(|f| (f.name, f.idx)).collect()
    }

    /// The place of the statement being walked.
    fn here(&self) -> Stands {
        let node = self.stack.iter().rev().find_map(|c| match c {
            Cont::Body { nodes, i } => i.checked_sub(1).and_then(|i| nodes.get(i)),
            _ => None,
        });
        node.map_or(Stands::END, |n| self.model.writers.at(n))
    }

    /// The size at `at` of the object of which this walk's own furthest write ends at `own`:
    /// what other walks wrote is in it (`Writers::size`); `None` where it is not known.
    fn size_now(&self, o: Option<&Named>, path: &str, own: i64, at: Stands) -> Option<i64> {
        let Some(o) = o else { return Some(own) };
        let size = self.judged_size(o, path, own, at);
        if size.unsure {
            self.model.writers.note(o.ns, path);
        }
        size.end
    }

    fn judged_size(&self, o: &Named, path: &str, own: i64, at: Stands) -> crate::writers::Size {
        let around = self.around();
        let cut = self.written.get(path).and_then(|w| w.cut.as_deref()).map(|(at, around)| Moment { at: *at, around });
        self.model.writers.size(o, own, &Reader { actor: self.template, me: self.actor, now: Moment { at, around: &around }, cut })
    }

    /// Bytes written to an `as_written` object, its size; checked, never wrapped (RC1 review).
    /// A write of `len` at `off`, whose end `past_end` has checked: the size is the end of the
    /// furthest write (a rewrite adds nothing, a write past the end leaves a hole, one of no
    /// bytes leaves the size, wherever it is).
    fn add_written(&mut self, path: Arc<str>, off: i64, len: i64) {
        let n = self.written_to(path);
        if len > 0 {
            *n = (*n).max(off + len);
        }
    }

    /// The end of this walk's own writes to an object, for one more: 0 of a file not written yet.
    fn written_to(&mut self, path: Arc<str>) -> &mut i64 {
        let own = self.written.entry(path).or_insert(Own { end: 0, cut: None, gone: false });
        own.gone = false;
        &mut own.end
    }

    /// A `fallocate` of `[off, off + len)` with `mode` on an as_written object.
    fn fallocate_written(&mut self, path: Arc<str>, off: i64, len: i64, mode: u64) -> ER<()> {
        let n = self.written_to(path);
        match fallocated(*n, off, len, mode) {
            Some(v) => *n = v,
            None => return other(format!("fallocate: the size, {n} and {off} + {len} bytes, passes 2^63-1")),
        }
        Ok(())
    }

    fn opened(&self, path: &Arc<str>, what: &str) -> ER<FileState> {
        match self.open.get(path) {
            Some(s) if self.tl.is_some() && s.by == OpenedBy::Lane => other(format!("{what} on `{path}`, which another lane of the timeline opened: a lane has the files it opened itself and those the actor had open where the timeline begins, so open it in this lane")),
            Some(s) if self.tl.is_some() && s.by == OpenedBy::Actor && what == "close" => other(format!("close on `{path}`, which the actor opened before the timeline: the actor closes it, after the timeline")),
            Some(s) => Ok(s.clone()),
            None => other(format!("{what} on `{path}`, which this actor has not opened")),
        }
    }

    fn op(&mut self, node: &'a Node) -> ER<Option<Next<'a>>> {
        // an op on the handle of an `open` that answered an error issues nothing (contract 0.34)
        if !self.failed.is_empty() {
            let h = match node {
                Node::Close(f) | Node::Fstat(f) | Node::Fsync(f) | Node::Fdatasync(f) => Some(&f.file),
                Node::Read { file, .. } | Node::Write { file, .. } | Node::Lseek { file, .. } | Node::Ioctl { file, .. } | Node::Fadvise { file, .. }
                | Node::Ftruncate { file, .. } | Node::Fallocate { file, .. } => Some(file),
                Node::Readdir { dir, .. } => Some(dir),
                _ => None,
            };
            if let Some(h) = h {
                let path = self.target(h)?.path;
                if self.failed.contains(&path) {
                    if matches!(node, Node::Close(_)) {
                        self.failed.remove(&path);
                    }
                    return Ok(None);
                }
            }
            if let Node::Open { file, .. } = node {
                let path = self.target(file)?.path;
                self.failed.remove(&path);
            }
        }
        match node {
            Node::Open { file, flags, mode, expect } => {
                let t = self.target(file)?;
                let append = flags.contains(&OpenFlag::APPEND);
                let trunc = flags.contains(&OpenFlag::TRUNC);
                if trunc && t.as_written.is_some() {
                    self.set_written(&t.path, 0, node);
                }
                let size = if t.as_written.is_some() { self.own(&t.path) } else { t.size };
                let append = append.then(|| size.unwrap_or(0));
                self.open.insert(t.path.clone(), FileState { pos: 0, size, as_written: t.as_written.clone(), capped: t.capped, append, listed: false, by: OpenedBy::Here });
                let aux = open_aux(flags, *mode);
                self.emit(OpKind::Open, t, None, 0, 0, 0, aux, expect, false)
            }
            Node::Close(f) => {
                let t = self.target(&f.file)?;
                self.opened(&t.path, "close")?;
                self.open.remove(&t.path);
                self.emit(OpKind::Close, t, None, 0, 0, 0, 0, &f.expect, false)
            }
            Node::Read { file, len, offset, repeat, expect } => {
                let t = self.target(file)?;
                let len = self.expr(len)?.as_int()?;
                if len < 0 {
                    return other(format!("read: negative length {len}"));
                }
                let st = self.opened(&t.path, "read")?;
                let size = if st.as_written.is_some() { self.own(&t.path) } else { st.size };
                let positioned = match offset {
                    Some(e) => Some(self.expr(e)?.as_int()?),
                    None => None,
                };
                let off = positioned.unwrap_or(st.pos);
                past_end(OpKind::Read, off, len)?;
                let count = match repeat {
                    Some(Repeat::Count(n)) => not_negative("read: repeat", self.expr(n)?.as_int()?)?,
                    _ => 1,
                };
                // what others wrote past this walk's own end is there to be read (RC4: ior-hard's
                // read-back on several hosts, of another rank's last block, was planned to return
                // nothing); where they did is not known, the read returns what it asks for
                let within = !matches!(repeat, Some(Repeat::UntilEof(_))) && !st.as_written.as_ref().is_some_and(|o| self.model.writers.shortened(o.ns)) && size.is_some_and(|s| off.saturating_add(len.saturating_mul(count)) <= s);
                let size = match (&st.as_written, size) {
                    (Some(o), Some(s)) if !within => match self.size_now(Some(o), &t.path, s, self.model.writers.at(node)) {
                        None if matches!(repeat, Some(Repeat::UntilEof(_))) => return others_write("until_eof on", &t.path),
                        n => n,
                    },
                    // planned whole, as V4 has it (the reader states the length), and said where the
                    // writes shown end before that (RC7: it was planned without a word)
                    (Some(o), None) if !matches!(repeat, Some(Repeat::UntilEof(_))) && !self.model.writers.told.load(std::sync::atomic::Ordering::Relaxed) => {
                        let at = self.model.writers.at(node);
                        let (to, there) = (off.saturating_add(len.saturating_mul(count)), self.judged_size(o, &t.path, 0, at));
                        if let Some(end) = there.end.filter(|end| !there.unsure && *end > 0 && to > *end && to > off) {
                            self.model.writers.note_past(at, &t.path, to, end);
                        }
                        None
                    }
                    _ => size,
                };
                if repeat.is_none() {
                    // the common case, without the sequence machinery
                    let bytes = expected(size, off, len);
                    if positioned.is_none() {
                        self.open.get_mut(&t.path).unwrap().pos = off + bytes;
                    }
                    let t = Target { capped: st.capped, ..t };
                    return self.emit(OpKind::Read, t, None, off, len, bytes, 0, expect, positioned.is_some());
                }
                let left = match repeat {
                    None => Left::Count(1),
                    Some(Repeat::Count(_)) => Left::Count(count),
                    Some(Repeat::UntilEof(_)) => {
                        let Some(size) = size else {
                            return other(format!("until_eof on `{}`: size unknown (an as_written object needs the creating writes at this position)", t.path));
                        };
                        if len == 0 {
                            return other("until_eof with a zero-length read");
                        }
                        Left::UntilEof { size, tail_done: false }
                    }
                };
                self.stack.push(Cont::Io(IoSeq { kind: OpKind::Read, path: t.path, seed: t.seed, off, len, size, positioned: positioned.is_some(), expect: expect.as_deref().unwrap_or(&[]), as_written: st.as_written, capped: st.capped, left, content: None }));
                Ok(None)
            }
            Node::Write { file, len, offset, repeat, expect } => {
                let t = self.target(file)?;
                let len = self.expr(len)?.as_int()?;
                if len < 0 {
                    return other(format!("write: negative length {len}"));
                }
                let st = self.opened(&t.path, "write")?;
                let positioned = match offset {
                    Some(e) => Some(self.expr(e)?.as_int()?),
                    None => None,
                };
                let n = match repeat {
                    Some(e) => not_negative("write: repeat", self.expr(e)?.as_int()?)?,
                    None => 1,
                };
                if let Some(o) = positioned {
                    past_end(OpKind::Write, o, len)?;
                }
                // `APPEND` puts each write at the file's end, wherever the position is and
                // whatever offset it states: Linux's `pwrite` ignores it on such an open
                let end = st.append.map(|e| if st.as_written.is_some() { self.own(&t.path).unwrap_or(e) } else { e });
                let off = end.or(positioned).unwrap_or(st.pos);
                past_end(OpKind::Write, off, len)?;
                if n == 0 {
                    return Ok(None);
                }
                if n == 1 {
                    if st.as_written.is_some() {
                        self.add_written(t.path.clone(), off, len);
                    }
                    if len > 0 {
                        self.open.get_mut(&t.path).unwrap().wrote_to(off + len, positioned.is_some());
                    }
                    return self.emit(OpKind::Write, t, None, off, len, len, 0, expect, positioned.is_some());
                }
                let content = match t.content {
                    Some((ns, ints)) => Some(self.content(ns, len, ints.as_ref())?),
                    None => None,
                };
                self.stack.push(Cont::Io(IoSeq { kind: OpKind::Write, path: t.path, seed: t.seed, off, len, size: None, positioned: positioned.is_some(), expect: expect.as_deref().unwrap_or(&[]), as_written: st.as_written, capped: false, left: Left::Count(n), content }));
                Ok(None)
            }
            Node::Lseek { file, offset, whence } => {
                let t = self.target(file)?;
                let off = self.expr(offset)?.as_int()?;
                let st = self.opened(&t.path, "lseek")?;
                let size = if st.as_written.is_some() { self.own(&t.path) } else { st.size };
                let pos = match whence {
                    Whence::SET => Some(off),
                    Whence::CUR => st.pos.checked_add(off),
                    Whence::END => match size {
                        Some(s) => match self.size_now(st.as_written.as_ref(), &t.path, s, self.model.writers.at(node)) {
                            Some(s) => s.checked_add(off),
                            None => return others_write("lseek END on", &t.path),
                        },
                        None => return other(format!("lseek END on `{}`: size unknown", t.path)),
                    },
                };
                let Some(pos) = pos else {
                    return other(format!("lseek by {off} on `{}`: the position passes 2^63-1", t.path));
                };
                if pos < 0 {
                    return other(format!("lseek to {pos} on `{}`", t.path));
                }
                if st.listed && (*whence, off) != (Whence::SET, 0) {
                    return other(format!("lseek of the listed directory `{}`: its position there is the file system's own, and only an lseek to 0 (`SET`) starts it again", t.path));
                }
                let open = self.open.get_mut(&t.path).unwrap();
                (open.pos, open.listed) = (pos, false);
                self.emit(OpKind::Lseek, t, None, off, 0, pos, *whence as u64, &None, false)
            }
            Node::Ioctl { file, request, expect } => {
                let t = self.target(file)?;
                self.opened(&t.path, "ioctl")?;
                self.emit(OpKind::Ioctl, t, None, 0, 0, 0, *request as u64, expect, false)
            }
            Node::Fadvise { file, advice, offset, len, expect } => {
                let t = self.target(file)?;
                let off = match offset {
                    Some(e) => self.expr(e)?.as_int()?,
                    None => 0,
                };
                let len = match len {
                    Some(e) => self.expr(e)?.as_int()?,
                    None => 0,
                };
                if off < 0 || len < 0 {
                    return other(format!("fadvise: offset {off}, len {len}"));
                }
                self.opened(&t.path, "fadvise")?;
                self.emit(OpKind::Fadvise, t, None, off, len, 0, *advice as u64, expect, false)
            }
            Node::Fstat(f) | Node::Fsync(f) | Node::Fdatasync(f) => {
                let t = self.target(&f.file)?;
                let kind = match node {
                    Node::Fstat(_) => OpKind::Fstat,
                    Node::Fsync(_) => OpKind::Fsync,
                    _ => OpKind::Fdatasync,
                };
                self.opened(&t.path, kind.name())?;
                self.emit(kind, t, None, 0, 0, 0, 0, &f.expect, false)
            }
            Node::Stat(f) => {
                let t = self.target(&f.file)?;
                self.emit(OpKind::Stat, t, None, 0, 0, 0, 0, &f.expect, false)
            }
            Node::Access { file, mode, expect } => {
                let t = self.target(file)?;
                self.emit(OpKind::Access, t, None, 0, 0, 0, crate::ast::AccessMode::bits(mode) as u64, expect, false)
            }
            Node::Unlink(f) => {
                let t = self.target(&f.file)?;
                self.take_away(t.as_written.as_ref(), &t.path, node);
                self.emit(OpKind::Unlink, t, None, 0, 0, 0, 0, &f.expect, false)
            }
            Node::Truncate { file, len, expect } => {
                let t = self.target(file)?;
                let len = self.expr(len)?.as_int()?;
                if t.as_written.is_some() && len >= 0 {
                    self.set_written(&t.path, len, node);
                }
                self.emit(OpKind::Truncate, t, None, 0, len, 0, 0, expect, false)
            }
            Node::Ftruncate { file, len, expect } => {
                let t = self.target(file)?;
                let len = self.expr(len)?.as_int()?;
                if self.opened(&t.path, "ftruncate")?.as_written.is_some() && len >= 0 {
                    self.set_written(&t.path, len, node);
                }
                self.emit(OpKind::Ftruncate, t, None, 0, len, 0, 0, expect, false)
            }
            Node::Fallocate { file, offset, len, mode, expect } => {
                let t = self.target(file)?;
                let off = match offset {
                    Some(e) => self.expr(e)?.as_int()?,
                    None => 0,
                };
                let len = self.expr(len)?.as_int()?;
                let bits = crate::ast::FallocFlag::mode(mode);
                if self.opened(&t.path, "fallocate")?.as_written.is_some() && off >= 0 && len >= 0 {
                    // what these move the end by is the file's end, whoever wrote it
                    if bits & (crate::ast::FallocFlag::COLLAPSE_RANGE.bit() | crate::ast::FallocFlag::INSERT_RANGE.bit()) != 0 {
                        if let Some(n) = self.own(&t.path) {
                            if let Some(n) = self.size_now(t.as_written.as_ref(), &t.path, n, self.model.writers.at(node)) {
                                self.set_written(&t.path, n, node);
                            }
                        }
                    }
                    self.fallocate_written(t.path.clone(), off, len, bits)?;
                }
                // the mode's bits: 0, the only mode before contract 0.14, hashes as it did
                self.emit(OpKind::Fallocate, t, None, off, len, 0, bits, expect, false)
            }
            Node::Mkdir { dir, mode, expect } => {
                let t = self.target(dir)?;
                self.emit(OpKind::Mkdir, t, None, 0, 0, 0, mode.unwrap_or(0o777) as u64, expect, false)
            }
            Node::Rmdir { dir, expect } => {
                let t = self.target(dir)?;
                self.emit(OpKind::Rmdir, t, None, 0, 0, 0, 0, expect, false)
            }
            Node::Rename { from, to, expect } => {
                let a = self.target(from)?;
                let b = self.target(to)?;
                if let Some(n) = self.own(&a.path) {
                    let n = self.size_now(a.as_written.as_ref(), &a.path, n, self.model.writers.at(node)).unwrap_or(n);
                    self.set_written(&b.path, n, node);
                }
                self.take_away(a.as_written.as_ref(), &a.path, node);
                self.emit(OpKind::Rename, a, Some(b.path), 0, 0, 0, 0, expect, false)
            }
            Node::Readdir { dir, expect, .. } => {
                let t = self.target(dir)?;
                self.opened(&t.path, "readdir")?;
                // the kernel keeps a directory's position: listed to its end, it gives nothing
                // more until it is rewound or opened again (names made since are the file
                // system's to show, where the entries are not known)
                let listed = std::mem::replace(&mut self.open.get_mut(&t.path).unwrap().listed, true);
                let entries = t.entries.map_or(-1, |n| if listed { 0 } else { n });
                self.emit(OpKind::Readdir, t, None, 0, 0, entries, 0, expect, false)
            }
            _ => unreachable!("control node in op()"),
        }
    }
}

impl Pending<'_> {
    fn empty() -> Self {
        Pending { kind: OpKind::Open, path: None, path2: None, offset: 0, len: 0, bytes: 0, aux: 0, expect: &[], positioned: false, seed: 0, capped: false, content: None }
    }
}

/// The end of a read or write of `len` at `off`: an op wholly inside 0 to 2^63-1, as the
/// kernel's `rw_verify_area` requires, or the error, never a wrapped offset (RC1 review).
fn past_end(kind: OpKind, off: i64, len: i64) -> ER<i64> {
    match off.checked_add(len) {
        Some(end) if off >= 0 => Ok(end),
        _ => other(format!("{}: offset {off} and length {len} reach outside 0 to 2^63-1", kind.name())),
    }
}

/// The size of a file of `size` bytes after a `fallocate` of `[off, off + len)` with `mode`: a
/// collapsed range shrinks it by `len`, an inserted one grows it by `len`, any other mode without
/// `KEEP_SIZE` extends it to the range's end. `None` past 2^63-1.
pub(crate) fn fallocated(size: i64, off: i64, len: i64, mode: u64) -> Option<i64> {
    use crate::ast::FallocFlag as F;
    if mode & F::COLLAPSE_RANGE.bit() != 0 {
        Some((size - len).max(0))
    } else if mode & F::INSERT_RANGE.bit() != 0 {
        size.checked_add(len)
    } else if mode & F::KEEP_SIZE.bit() == 0 {
        off.checked_add(len).map(|e| size.max(e))
    } else {
        Some(size)
    }
}

/// The size of an `as_written` object every instance writes: no walk knows the others' writes.
fn others_write<T>(what: &str, path: &str) -> ER<T> {
    other(format!("{what} `{path}`: every instance writes this as_written object, not all to one end, so its size is not known to one of them (V4): state the length or the offset"))
}

/// Bytes a read of `len` at `off` returns against a file of known `size`.
fn expected(size: Option<i64>, off: i64, len: i64) -> i64 {
    match size {
        Some(s) => (s - off).clamp(0, len),
        None => len,
    }
}

/// Paths the planner of a dry run holds before it forgets them all (`drive`).
const DRY_PATHS: usize = 1 << 16;

/// Feed a VM's events to a `Sink` until the walk it has started ends. A `Fork` the sink
/// declines is walked inline. The sink's `finish` is the caller's to call. A timeline's ops
/// reach the sink as the planner's records (`plan.rs`), as a run's executor gets them; a dry
/// run completes each op as it is walked, so the planner's paths are forgotten from time to time.
pub fn drive<'m, 'a: 'm, S: Sink<'m, 'a>>(vm: &mut Vm<'m, 'a>, sink: &mut S) -> Result<()> {
    let mut planner: Option<crate::plan::Planner> = None;
    loop {
        match vm.next_at()? {
            None => return Ok(()),
            Some((Event::Op(op, ctx), Some(at))) => {
                let p = planner.get_or_insert_with(Default::default);
                let rec = p.record(Some(at), &op, &ctx);
                if p.paths() >= DRY_PATHS {
                    p.retire(|_| true);
                }
                sink.reached(at.plan)?;
                if at.plan < 0 {
                    sink.history(&rec.op(), at.plan)?
                } else {
                    sink.op(&rec.op(), &ctx)?
                }
            }
            Some((Event::Op(op, ctx), None)) => sink.op(&op, &ctx)?,
            Some((Event::Control(c, ctx), _)) => sink.control(c, &ctx)?,
            Some((Event::Trace(t, ctx), _)) => sink.trace(&t, &ctx)?,
            Some((Event::Span(begin), _)) => sink.span(begin)?,
            Some((Event::Fork(kind), _)) => {
                let forked = {
                    let snap = || vm.snapshot();
                    sink.fork(&kind, &snap)?
                };
                if forked {
                    vm.accept_fork();
                } else {
                    vm.inline_fork();
                }
            }
        }
    }
}

/// Run one actor instance of `template` to completion through `sink`, `finish` included.
pub fn run_actor<'m, 'a: 'm, S: Sink<'m, 'a>>(model: &'m Model<'a>, template: &'a str, actor: i64, count: i64, mut sink: S) -> Result<S> {
    let a = model.ast.actors.get(template).ok_or_else(|| anyhow!("no actor `{template}`"))?;
    let mut vm = Vm::new(model, template, actor, count);
    vm.start(&a.body);
    drive(&mut vm, &mut sink).and_then(|_| sink.finish()).with_context(|| format!("actor `{template}` instance {actor}"))?;
    let (sum, n) = vm.demand();
    sink.demand(sum, n);
    sink.groups(vm.take_groups());
    sink.tally(vm.take_tally());
    Ok(sink)
}

/// `run_actor`, its timelines of run order (contract 0.30) fed from the log of a run in
/// `order` (`order.rs`): the walk of that run. The log must end where the walk does.
pub fn run_actor_ordered<'m, 'a: 'm, S: Sink<'m, 'a>>(model: &'m Model<'a>, template: &'a str, actor: i64, count: i64, mut sink: S, order: &std::path::Path) -> Result<S> {
    let a = model.ast.actors.get(template).ok_or_else(|| anyhow!("no actor `{template}`"))?;
    if !crate::ast::body_has_run_order(&a.body) {
        return run_actor(model, template, actor, count, sink);
    }
    let log = Arc::new(Mutex::new(crate::order::Reader::open(order, template, actor)?));
    let mut vm = Vm::new(model, template, actor, count);
    let next = log.clone();
    vm.order_from_log(Box::new(move || next.lock().unwrap().next()));
    vm.start(&a.body);
    drive(&mut vm, &mut sink).and_then(|_| sink.finish()).and_then(|_| log.lock().unwrap().finish()).with_context(|| format!("actor `{template}` instance {actor}"))?;
    let (sum, n) = vm.demand();
    sink.demand(sum, n);
    sink.groups(vm.take_groups());
    sink.tally(vm.take_tally());
    Ok(sink)
}

/// The longest history any timeline's window declares, in ns (contract 0.37): its `history`
/// reads parameters and literals alone (V41), so instance 0 of each template evaluates it. A
/// state's plan at time zero is empty when this is 0 (`state.rs`).
pub fn window_history<'a>(model: &'a Model<'a>) -> Result<i64> {
    let mut most = 0i64;
    for (template, a) in &model.ast.actors {
        fn windows<'a>(nodes: &'a [Node], out: &mut Vec<&'a Expr>) {
            for n in nodes {
                match n {
                    Node::Timeline { window: Some(w), .. } => out.extend(w.history.as_ref()),
                    Node::Loop { body, .. } | Node::Parallel { body, .. } | Node::Phase { body, .. } | Node::Span { body, .. } => windows(body, out),
                    Node::Cond { then, otherwise, .. } => {
                        windows(then, out);
                        if let Some(o) = otherwise {
                            windows(o, out);
                        }
                    }
                    _ => {}
                }
            }
        }
        let mut found: Vec<&'a Expr> = Vec::new();
        windows(&a.body, &mut found);
        if found.is_empty() {
            continue;
        }
        let mut vm = Vm::new(model, template, 0, 1);
        for e in found {
            let h = vm.expr(e).map_err(|e| vm.wrap(e))?.as_int()?;
            most = most.max(h);
        }
    }
    Ok(most)
}

/// Instance counts of every actor template (`count` defaults to `replicas`).
pub fn actor_counts<'a>(model: &'a Model<'a>) -> Result<Vec<(&'a str, i64)>> {
    let mut out = Vec::new();
    for (name, a) in &model.ast.actors {
        let count = match &a.count {
            None => model.cfg.replicas,
            Some(e) => {
                let mut vm = Vm::new(model, name, 0, model.cfg.replicas.max(1));
                vm.eval_int(e).with_context(|| format!("actor `{name}` count"))?
            }
        };
        if count < 0 {
            bail!("actor `{name}`: count {count}");
        }
        out.push((name.as_str(), count));
    }
    Ok(out)
}

/// A content's expression as `(base, k)`, its value `base + k · word` (A4): sums, differences,
/// negations, and products by a factor free of `word`, of `word` terms; every part free of `word`
/// evaluated by `eval` once. `None` for anything else (a `word` under another node, a product of
/// two, a part past i64), which the interpreter then makes a word at a time. A node is free of
/// `word` when its debug form names none: a false "names one" only costs the fast path.
/// Whether `e` reads `word` anywhere (brief item 94's fix (1a): by its structure, where it was a
/// search of the expression formatted, on every write).
fn mentions_word(e: &Expr) -> bool {
    crate::ast::any_expr_node(e, &|n| matches!(n, ExprNode::Word(_)))
}

fn affine_in_word<'a>(e: &'a Expr, eval: &mut dyn FnMut(&'a Expr) -> ER<i64>) -> ER<Option<(i64, i64)>> {
    let node = match e {
        Expr::Lit(_) => return Ok(Some((eval(e)?, 0))),
        Expr::Node(n) => n.as_ref(),
    };
    let add = |a: (i64, i64), b: (i64, i64)| Some((a.0.checked_add(b.0)?, a.1.checked_add(b.1)?));
    let neg = |a: (i64, i64)| Some((a.0.checked_neg()?, a.1.checked_neg()?));
    Ok(match node {
        ExprNode::Word(_) => Some((0, 1)),
        ExprNode::Add([a, b]) => match (affine_in_word(a, eval)?, affine_in_word(b, eval)?) {
            (Some(x), Some(y)) => add(x, y),
            _ => None,
        },
        ExprNode::Sub([a, b]) => match (affine_in_word(a, eval)?, affine_in_word(b, eval)?) {
            (Some(x), Some(y)) => neg(y).and_then(|y| add(x, y)),
            _ => None,
        },
        ExprNode::Neg(a) => affine_in_word(a, eval)?.and_then(neg),
        ExprNode::Mul([a, b]) => match (affine_in_word(a, eval)?, affine_in_word(b, eval)?) {
            (Some((c, 0)), Some((b0, k))) | (Some((b0, k)), Some((c, 0))) => b0.checked_mul(c).zip(k.checked_mul(c)),
            _ => None,
        },
        _ if mentions_word(e) => None,
        _ => Some((eval(e)?, 0)),
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A content's expression read as `base + k · word` (A4: the words of IOR's buffer made by
    /// a loop, not the interpreter, a word at a time): sums, differences, negations, and products
    /// by a word-free factor of one `word` term decompose, the word-free parts evaluated once;
    /// anything else, a `word` under any other node or multiplied by itself, does not.
    #[test]
    fn a_content_affine_in_its_word_decomposes_and_nothing_else_does() {
        let e = |j: &str| serde_json::from_str::<Expr>(j).unwrap();
        fn ok<T>(r: ER<T>) -> T {
            r.unwrap_or_else(|_| panic!("an evaluation error"))
        }
        let lit = |x: &Expr| match x {
            Expr::Lit(l) => match Value::from_literal(l) {
                Value::Int(n) => Ok(n),
                v => other(format!("{v:?}")),
            },
            _ => other("not a literal"),
        };
        let ior = e(r#"{"add": [{"mul": [3, 4294967296]}, {"add": [7, {"word": {}}]}]}"#);
        assert_eq!(ok(affine_in_word(&ior, &mut |x| lit(x))), Some((3 * (1 << 32) + 7, 1)));
        let mixed = e(r#"{"sub": [{"mul": [{"word": {}}, 3]}, {"neg": {"add": [{"word": {}}, 2]}}]}"#);
        assert_eq!(ok(affine_in_word(&mixed, &mut |x| lit(x))), Some((2, 4)), "3w - (-(w + 2)) = 4w + 2");
        assert_eq!(ok(affine_in_word(&e("5"), &mut |x| lit(x))), Some((5, 0)));
        for no in [r#"{"mod": [{"word": {}}, 5]}"#, r#"{"mul": [{"word": {}}, {"word": {}}]}"#, r#"{"max": [{"word": {}}, 1]}"#] {
            assert_eq!(ok(affine_in_word(&e(no), &mut |x| lit(x))), None, "{no}");
        }
        // an overflow is the interpreter's to report: no decomposition
        assert_eq!(ok(affine_in_word(&e(r#"{"add": [9223372036854775807, {"word": {}}]}"#), &mut |x| lit(x))), Some((i64::MAX, 1)));
        assert_eq!(ok(affine_in_word(&e(r#"{"mul": [{"add": [9223372036854775807, 1]}, {"word": {}}]}"#), &mut |x| lit(x))), None);
    }

    /// Brief item 94's fix (1a): whether an expression reads `word` is found by its structure,
    /// wherever the node stands (an arm of a `cond` or a `table`, a distribution's argument, a
    /// handle's field), never by formatting the expression, which the profile of
    /// mdworkbench-bench found on every write.
    #[test]
    fn a_word_is_found_by_the_expression_s_structure() {
        let e = |j: &str| serde_json::from_str::<Expr>(j).unwrap();
        for yes in [
            r#"{"word": {}}"#,
            r#"{"min": [1, {"word": {}}]}"#,
            r#"{"cond": {"if": true, "then": 1, "else": {"add": [{"word": {}}, 2]}}}"#,
            r#"{"table": {"at": 3, "keys": [1, 3], "values": [5, {"word": {}}], "else": 0}}"#,
            r#"{"table": {"at": {"word": {}}, "from": [0, 10]}}"#,
            r#"{"draw": {"uniform": {"lo": 0, "hi": {"word": {}}}}}"#,
            r#"{"size": {"object": {"namespace": "o", "fields": {"i": {"word": {}}}}}}"#,
            r#"{"and": [true, {"lt": [{"word": {}}, 4]}]}"#,
        ] {
            assert!(mentions_word(&e(yes)), "{yes}");
        }
        for no in [r#"5"#, r#"{"add": [{"param": "word"}, {"ref": "w"}]}"#, r#"{"field": "word"}"#, r#"{"draw": {"const": 4}}"#] {
            assert!(!mentions_word(&e(no)), "{no}");
        }
    }

    fn int(v: Option<Option<Value>>) -> Option<i64> {
        v.flatten().map(|v| match v {
            Value::Int(n) => n,
            v => panic!("{v:?}"),
        })
    }

    /// Keys that share their index (an `at` in a short loop nested in a long one: the index
    /// repeats, the outer loop's moves) are shed like any others: the cache stays bounded and
    /// keeps the entries inserted last.
    #[test]
    fn the_at_cache_is_bounded_when_indices_repeat() {
        let mut c = AtCache::default();
        let n = 3 * AT_CACHE_MAX as i64;
        for j in 0..n {
            c.insert((1, 0, vec![j]), Some(Value::Int(j)));
            assert!(c.len() <= AT_CACHE_MAX, "{} entries after {j}", c.len());
        }
        let (newest, oldest_kept) = (n - 1, n - AT_CACHE_MAX as i64 / 2);
        assert_eq!(int(c.get(&(1, 0, vec![newest]))), Some(newest), "the newest entry is kept");
        assert_eq!(int(c.get(&(1, 0, vec![oldest_kept]))), Some(oldest_kept), "so is one inserted half a cache before it");
        assert_eq!(int(c.get(&(1, 0, vec![0]))), None, "the first is shed");
    }

    /// Of entries with different indices, those with the larger are kept, whatever the order
    /// they were inserted in.
    #[test]
    fn the_at_cache_keeps_the_larger_indices() {
        let mut c = AtCache::default();
        let n = AT_CACHE_MAX as i64;
        for i in (0..n).rev() {
            c.insert((1, i, vec![]), Some(Value::Int(i)));
        }
        assert_eq!(c.len(), AT_CACHE_MAX);
        c.insert((1, -1, vec![]), Some(Value::Int(-1)));
        assert_eq!(c.len(), AT_CACHE_MAX / 2 + 1);
        assert_eq!(int(c.get(&(1, n - 1, vec![]))), Some(n - 1), "the first inserted, the largest index, is kept");
        assert_eq!(int(c.get(&(1, n / 2, vec![]))), Some(n / 2));
        assert_eq!(int(c.get(&(1, n / 2 - 1, vec![]))), None, "the smaller half is shed");
        assert_eq!(int(c.get(&(1, -1, vec![]))), Some(-1), "the value just inserted is kept");
    }

    /// What a fork shares is every value held, in few layers whatever the number of forks, each
    /// value copied a number of times that grows with the logarithm of the cache, though every
    /// share is still held; and the whole stays bounded (RC2 review).
    #[test]
    fn a_share_of_the_at_cache_copies_little_and_stays_bounded() {
        let mut c = AtCache::default();
        let n = 3 * AT_CACHE_MAX as i64;
        let mut held = std::collections::VecDeque::new();
        let mut copied = 0;
        for i in 0..n {
            let before = c.base.iter().map(Arc::as_ptr).collect::<Vec<_>>();
            c.insert((1, i, vec![]), Some(Value::Int(i)));
            let kid = c.share();
            copied += kid.base.iter().filter(|m| !before.contains(&Arc::as_ptr(m))).map(|m| m.len()).sum::<usize>();
            assert!(kid.base.len() <= 17 && kid.len() == 0, "{} layers after {i}", kid.base.len());
            assert!(kid.base.iter().map(|m| m.len()).sum::<usize>() <= AT_CACHE_MAX);
            for j in [i, i - 1, i - AT_CACHE_MAX as i64 / 4] {
                assert_eq!(int(kid.get(&(1, j, vec![]))), (j >= 0).then_some(j), "value {j} after {i}");
            }
            held.push_back(kid);
            if held.len() > 100 {
                held.pop_front();
            }
        }
        assert!(copied < 30 * n as usize, "{copied} entries copied for {n} shares");
    }

    /// RC1 review: the geometry cache always kept the file it had just computed, so one file of
    /// n samples (a dataset of one big shard) held a table of n offsets in every VM. A file of
    /// more samples than the bound held its size alone, and its offsets cost O(n) draws each
    /// again (RC1 review); it now holds an anchor every k samples, an offset draws at most k-1
    /// sizes from its anchor, and what the cache answers is `DsMeta`'s to the bit.
    #[test]
    fn the_geometry_cache_never_holds_more_offsets_than_its_bound() {
        use crate::eval::tests::SIZE_DRAWS;
        let draws = || SIZE_DRAWS.with(|c| c.replace(0));
        let tfrecord = r#", "format": {"class": "tfrecord", "reader": "tf.data", "framing": {"columns": [{"row_header": 12, "row_footer": 4, "weight": 1}]}}"#;
        // one column in units smaller and larger than k, with every header, footer, and alignment
        let units = |unit: i64| {
            format!(
                r#", "format": {{"class": "tfrecord", "reader": "tf.data", "framing": {{"unit": {unit}, "file_header": 4, "file_header_per_unit": 3, "unit_header": 9,
                  "unit_header_per_sample": 2, "unit_footer": 5, "unit_footer_per_sample": 1, "unit_align": 16, "file_footer": 7, "file_align": 64,
                  "columns": [{{"header": 3, "row_header": 4, "row_footer": 1, "row_align": 8, "align": 32, "weight": 1}}]}}}}"#
            )
        };
        let cap = 30;
        for format in [String::new(), tfrecord.to_string(), units(1), units(3), units(7), units(40)] {
            // files of 100, 100, and 20 samples: two past the bound, one under it
            let text = format!(
                r#"{{"ast": "0.36", "name": "t",
                  "datasets": {{"d": {{"layout": "compound", "pattern": "d/{{id:04}}.bin", "count": 220, "samples_per_file": 100,
                     "size": {{"lognormal": {{"median": 1000, "sigma": 0.5, "min": 1}}}}, "seed": 7, "access": "map"{format}}}}},
                  "actors": {{"gpu": {{"body": [{{"stat": {{"file": {{"file": {{"dataset": "d", "id": 0}}}}}}}}]}}}}}}"#
            );
            let loaded = crate::load_str(&text).unwrap_or_else(|e| panic!("{e:#}"));
            let cfg = Config { seed: 1, replicas: 1, overrides: vec![], sets: vec![], st_blksize: Default::default(), hosts: 1 };
            let params = Params::new(&loaded.ast, &cfg).unwrap();
            let model = build_model(&loaded.ast, &cfg, &params).unwrap();
            let meta = &model.datasets[0];
            let mut vm = Vm::new(&model, "gpu", 0, 1);
            for file in [0, 2, 1, 2, 0, 1] {
                let g = vm.file_geom_within(0, file, cap).expect("a container file's geometry");
                assert!(geom_held(&vm.geom) <= cap, "format `{format}`: {} offsets held after file {file}", geom_held(&vm.geom));
                assert_eq!(g.size, meta.file_size(file).unwrap(), "format `{format}` file {file}");
                let n = meta.samples_in_file(file).unwrap();
                let k = g.every;
                assert!(g.anchors.as_ref().is_some_and(|a| a.len() <= cap), "format `{format}` file {file}: anchors {:?}", g.anchors.as_ref().map(|a| a.len()));
                assert!(k >= 1 && (n as usize > cap || k == 1), "format `{format}` file {file}: {n} samples, every {k}");
                for id in file * 100..file * 100 + n {
                    draws();
                    let got = meta.offset_from_geom(&g, id);
                    let d = draws();
                    assert_eq!(got, Some(meta.sample_offset(id).unwrap()), "format `{format}` sample {id}");
                    assert!(d < k as u64, "format `{format}` sample {id}: {d} size draws from an anchor every {k}");
                }
            }
            // through the VM: what it reads is DsMeta's, at most k-1 draws once its file is held
            for (max, what) in [(cap, "the test bound"), (GEOM_OFFSETS, "the production bound")] {
                let mut vm = Vm::new(&model, "gpu", 0, 1);
                let mut held = None;
                for id in (0..220).rev() {
                    let want = meta.sample_offset(id).unwrap();
                    draws();
                    assert_eq!(vm.sample_offset_within(0, id, max).ok(), Some(want), "format `{format}` sample {id} at {what}");
                    let d = draws();
                    assert!(geom_held(&vm.geom) <= max, "format `{format}` at {what}: {} anchors held", geom_held(&vm.geom));
                    let k = vm.geom.last().unwrap().1.every;
                    assert!(held != Some(id / 100) || d < k as u64, "format `{format}` sample {id} at {what}: {d} size draws, every {k}");
                    held = Some(id / 100);
                }
            }
        }
    }
}
