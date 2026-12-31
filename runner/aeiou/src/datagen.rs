//! `aeiou datagen`: write the corpus an abstract declares, from the same names, sizes, and
//! dataset seeds the runner computes, with the payload of `payload.rs`, and a manifest at
//! each dataset root (`schema/README.md` §6). Files are written in parallel by id with no
//! per-file structure. The manifest is written first, `writing`, and rewritten every
//! `--progress-secs` with the ids not yet written and flushed, and `complete` at the end
//! (`DESIGN_REVIEW.md` §3.70), each time atomically.
//!
//! **Several hosts** (`--ranks R --rank r --coordinator`, 2026-10-04, `DESIGN_REVIEW.md`
//! §3.62). The ids of every `files` dataset are handed out in runs from one queue on rank 0,
//! in id order (§3.70, 2026-10-12: so an interrupted corpus is whole directories, a band of
//! partial ones, and nothing past it; and the hosts share the load), and each `array`
//! dataset is written whole by one rank (the i-th array
//! dataset by rank `i mod R`: several hosts writing one NFS file serialize on the server, so
//! the split buys nothing). Every rank checks that the roots are empty before the start gate,
//! writes after it, `syncfs`es, and sends its counts; rank 0 writes the manifests once every
//! rank has reported, so a manifest means the whole corpus is there. A single host is the
//! same path with no coordinator.
//!
//! **O_DIRECT, always.** Datagen never reads what it writes, the client's page cache is what
//! a benchmark must not have warm, and a page cache near full makes every eviction dearer, so
//! files are written with `O_DIRECT` in 1 MiB aligned blocks; a tail that is not a multiple
//! of 4 KiB is written as is where the filesystem allows (NFS does) and otherwise padded and
//! truncated to length. A root that refuses `O_DIRECT` (tmpfs before Linux 6.6) falls back
//! to the page cache, said once. Each direct write completes before the next, so a crash
//! leaves a strict prefix of every file: a file of the right size is a whole file, which is
//! what a later `--resume` will rely on.
//!
//! **Object datasets** (`protocol: s3`, `object.rs`): each file is one object, sent as
//! one `PUT` or, when larger than `object::DEFAULT_PART`, a multipart upload in parts of
//! that size (larger for an object over 78 GiB, `object::part_for`), each part made and sent
//! before the next; the root's emptiness is a `LIST`, the
//! manifest one `PUT` (atomic, so no temporary name), and there is no `syncfs`. An `array`
//! dataset, a sparse layout written at offsets, has no object form and is refused.
//!
//! **Writers.** Each writer (`--writers`, a thread each) claims a run, writes it in id order,
//! and claims the next (over the coordinator, one claim ahead). A run is a directory of the
//! pattern (`{id div N}`), or `FLAT_RUN` ids of a flat one, cut smaller only when there are
//! fewer runs than writers on all hosts, because Linux takes the parent directory's lock
//! exclusively for every create, and on NFS the `OPEN` round trip runs under it: threads
//! creating in one directory serialize. A shrink claims its runs from the top down and
//! removes each from its highest id down. Rank 0 records a claim mark in the manifest before
//! handing out a run past it, so a settle knows how far strays can reach. An array file is
//! cut into 64 MiB pieces for the owner's writers (`pwrite` at disjoint offsets), and in
//! them only the slots' contents are written: each slot's tail is a hole.
//!
//! **Stopping.** Ctrl-C (`SIGINT`) or `SIGTERM` on any host stops every host: each stops
//! claiming, leaves the file it is writing, notes what it finished, flushes, and reports; rank
//! 0 writes the manifests once more (`stopped`), and every host exits 130 (143 the host a
//! `SIGTERM` reached). A second signal exits at once.
//! A host that fails stops the others the same way, but each reports its error and exits 1.

use std::alloc::{alloc_zeroed, dealloc, Layout};
use std::collections::BTreeMap;
use std::fs::{File, OpenOptions};
use std::io::Write;
use std::ops::{Deref, DerefMut};
use std::os::fd::AsRawFd;
use std::os::unix::fs::{FileExt, OpenOptionsExt};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

use anyhow::{bail, Context, Result};
use serde_json::{json, Value};

use crate::claim::{self, At, Claim, CLAIM};
use crate::coord::{Coordinator, Server, Tcp};
use crate::eval::{Config, DirScheme, DsMeta, Model, Params};
use crate::payload::{self, Filler, Manifest, PayloadSpec, BLOCK};

/// The alignment `O_DIRECT` wants of a buffer and a length (the largest common logical block).
pub const ALIGN: usize = 4096;
/// An array file is written in pieces of this many bytes, one per writer at a time.
const REGIONS_PIECE: u64 = 64 << 20;
/// The ids of a run of a pattern without `{id div N}` directories.
pub const FLAT_RUN: i64 = 1000;
/// Rank 0 moves the claim mark this many bands (a run for every writer on every host) past a
/// run it hands out beyond it, so the mark costs one manifest write every few bands.
const MARK_BANDS: usize = 4;

#[derive(Debug, Clone)]
pub struct DatagenOpts {
    pub root: PathBuf,
    /// The datasets placed elsewhere (`endpoint.rs`).
    pub endpoints: crate::endpoint::Endpoints,
    pub writers: usize,
    pub dedupe: u64,
    pub compress: u64,
    /// Only these datasets (all when empty).
    pub datasets: Vec<String>,
    /// This host among `ranks`.
    pub rank: i64,
    pub ranks: i64,
    /// How often each rank flushes and reports what it has finished, and rank 0 rewrites the
    /// manifests (`--progress-secs`).
    pub progress: Duration,
    /// `--resume`: the manifest of the one dataset to finish (`DESIGN_REVIEW.md` §3.70); the
    /// ids it lists as unfinished are written again, whole, and nothing else.
    pub resume: Option<Manifest>,
    /// `--grow` / `--shrink`, begun by this datagen: `resume` then holds `resize_manifest`'s
    /// manifest, which names the new count.
    pub resize: Option<Resize>,
    /// `--settle`, begun by this datagen: `resume` then holds `settle_manifest`'s manifest,
    /// which names the settled count.
    pub settle: Option<Resize>,
    /// Ctrl-C or `SIGTERM` stops every host (`run::catch_stop_signals`; the command line's, not a
    /// library caller's).
    pub sigint: bool,
    /// `--ignore-space`: write a corpus larger than the free space (`check_space`).
    pub ignore_space: bool,
    /// The state at time zero (contract 0.38, `state.rs`), planned on each host before the gate and
    /// made after its datasets, before its part goes to rank 0; `None` when the abstract has none or this datagen
    /// writes only some datasets.
    pub state: Option<StateWork>,
}

/// A state made inside the datagen: the run's rotation, and the lines that say what came of it.
#[derive(Debug, Clone, Default)]
pub struct StateWork {
    pub rotate: i64,
    pub out: Arc<Mutex<Vec<String>>>,
}

impl DatagenOpts {
    /// The manifest a grow, shrink, or settle begun by this datagen replaces: rank 0 writes
    /// the new one before the gate and puts this one back when the gate does not open.
    fn begun(&self) -> Option<&Manifest> {
        self.resize.as_ref().or(self.settle.as_ref()).map(|r| &r.original)
    }
}

#[derive(Debug, Clone)]
pub struct Resize {
    /// The manifest replaced (a grow's or shrink's complete corpus, a settle's unfinished
    /// one), put back when the start gate does not open.
    pub original: Manifest,
}

/// A datagen stopped by Ctrl-C or `SIGTERM` (`aeiou` exits 130, 143 on the host a `SIGTERM`
/// stopped); what it finished is recorded.
#[derive(Debug)]
pub struct Stopped(pub String);

impl std::fmt::Display for Stopped {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(&self.0)
    }
}

impl std::error::Error for Stopped {}

/// A write left because the datagen is stopping; not a failure.
#[derive(Debug)]
pub(crate) struct Halted;

impl std::fmt::Display for Halted {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("stopped")
    }
}

impl std::error::Error for Halted {}

/// `e` says what it was doing was left because the datagen is stopping, no failure: between two
/// blocks or parts, or in a request the store did not answer.
fn left(e: &anyhow::Error) -> bool {
    e.is::<Halted>() || crate::object::unanswered(e)
}

/// Dropped, it ends the threads beside a datagen's writes; and unless the writes went well
/// (`.3`), stops the datagen (`.2`), so that no request still out is waited for without end (RC4).
struct Over<'a>(&'a AtomicBool, &'a std::sync::mpsc::Sender<()>, &'a AtomicBool, std::cell::Cell<bool>);

impl Drop for Over<'_> {
    fn drop(&mut self) {
        if !self.3.get() {
            self.2.store(true, Ordering::Relaxed);
        }
        self.0.store(true, Ordering::Relaxed);
        let _ = self.1.send(());
    }
}

/// Start `f` on a thread of `s`, `what` for the message: a host at its limit of tasks starts none,
/// an error like another. `Scope::spawn` panics there, inside a scope that then waits for the
/// threads it has (RC4).
pub(crate) fn thread_in<'s, 'e, T: Send + 's>(s: &'s std::thread::Scope<'s, 'e>, what: &str, f: impl FnOnce() -> T + Send + 's) -> Result<std::thread::ScopedJoinHandle<'s, T>> {
    std::thread::Builder::new().spawn_scoped(s, f).with_context(|| format!("starting a thread for {what} (at EAGAIN the host is at its limit of tasks: `ulimit -u`, or the `pids.max` of its cgroup)"))
}

/// A writer's body, its panic an error of the writer's.
pub(crate) fn caught(f: impl FnOnce()) -> Result<()> {
    std::panic::catch_unwind(std::panic::AssertUnwindSafe(f)).map_err(crate::run::panicked)
}

/// The coordinator of a datagen on several hosts: this rank's client, and rank 0's server.
pub struct Hosts<'a> {
    pub tcp: &'a Tcp,
    pub server: Option<&'a Server>,
}

/// The rounds in which the hosts make a state together (`state::Talk`): each host's document goes
/// to rank 0 as a `Done`, and rank 0 gives every host all of them. The last `Done`, each host's part
/// of the datagen, comes after them.
pub struct Rounds<'a> {
    hosts: Option<&'a Hosts<'a>>,
    n: AtomicU64,
}

impl<'a> Rounds<'a> {
    pub fn new(hosts: Option<&'a Hosts<'a>>) -> Self {
        Rounds { hosts, n: AtomicU64::new(0) }
    }
}

impl crate::state::Talk for Rounds<'_> {
    fn round(&self, mine: Value) -> Result<BTreeMap<i64, Value>> {
        let Some(h) = self.hosts else { return crate::state::Alone.round(mine) };
        let n = self.n.fetch_add(1, Ordering::Relaxed) + 1;
        h.tcp.done(&mine)?;
        if let Some(server) = h.server {
            let docs = server.gathered()?;
            server.judge(json!({"round": n, "docs": docs}))?;
            return Ok(docs);
        }
        Ok(serde_json::from_value(h.tcp.round(n)?)?)
    }
}

pub struct DatasetResult {
    pub name: String,
    pub root: PathBuf,
    /// Written by this rank.
    pub files: u64,
    pub bytes: u64,
    /// Written by every rank (this rank's alone on one host).
    pub total_files: u64,
    pub total_bytes: u64,
    /// Of a resume's object keys, those found already in the store and not sent again: by
    /// this rank, and by every rank.
    pub found: u64,
    pub total_found: u64,
    pub id: String,
    pub elapsed: Duration,
    /// This rank wrote the manifest (rank 0; the only rank on one host).
    pub wrote_manifest: bool,
    /// An `array` dataset another rank owns.
    pub owner: Option<i64>,
    /// A container's class and writer, `class, writer`.
    pub format: Option<String>,
}

fn now_secs() -> u64 {
    SystemTime::now().duration_since(UNIX_EPOCH).map(|d| d.as_secs()).unwrap_or(0)
}

/// Now, in seconds to the millisecond (`progress.updated`, which the live check compares
/// with windows of a fraction of a second in tests).
pub fn now_f64() -> f64 {
    let t = SystemTime::now().duration_since(UNIX_EPOCH).map(|d| d.as_secs_f64()).unwrap_or(0.0);
    (t * 1000.0).round() / 1000.0
}

/// Refuse to finish a corpus a datagen may still be writing: one whose manifest was updated
/// less than two progress windows ago and does not say its datagen stopped
/// (`DESIGN_REVIEW.md` §3.70; a manifest from before the window was recorded counts 30 s).
pub fn check_not_live(m: &Manifest, what: &str) -> Result<()> {
    let p = &m.progress;
    if !p["stopped"].is_null() {
        return Ok(());
    }
    let secs = p["progress_secs"].as_f64().unwrap_or(30.0);
    let age = now_f64() - p["updated"].as_f64().unwrap_or(0.0);
    if age < 2.0 * secs {
        let show = |x: f64| if x >= 10.0 { format!("{x:.0}") } else { format!("{:.3}", x).trim_end_matches('0').trim_end_matches('.').to_string() };
        // a time ahead of this clock: this host's clock was stepped back (a virtual machine's
        // under load), or the writing host's runs ahead
        let when = if age < 0.0 { format!("{} s ahead of this host's clock", show(-age)) } else { format!("{} s ago", show(age)) };
        bail!("{what}: the manifest was updated {when} and its datagen notes progress every {} s, so it may still be writing; stop it, or wait until {} s have passed since the update", show(secs), show(2.0 * secs));
    }
    Ok(())
}

/// The manifest of the dataset at `root`, a directory or `s3://BUCKET[/PREFIX]`, for `--resume`.
pub fn resume_manifest(root: &str) -> Result<Manifest> {
    if crate::object::is_uri(root) {
        let store = crate::object::Store::open(root)?;
        Manifest::read_object(&store, "")
    } else {
        Manifest::read(Path::new(root))
    }
}

/// Whether the datagen that is `owner` is dead by the manifest `m` it wrote: begun before `m` was last
/// updated, and `m` past its live check (`check_not_live`).
fn dead_by_manifest(m: &Manifest, owner: &Value) -> bool {
    m.progress["updated"].as_f64().zip(owner["at"].as_f64()).is_some_and(|(noted, begun)| begun <= noted) && check_not_live(m, "").is_ok()
}

/// Refuse the dataset root `at`, as `what` names it, while a datagen is at work on it, or may be: what
/// follows from its manifest, to finish or to remove the corpus, is for one that ended.
pub fn check_unclaimed(at: &At, what: &str) -> Result<()> {
    let over = |o: &Value| match at {
        At::Dir(d) => Manifest::read(d),
        At::Key(s, rest) => Manifest::read_object(s, rest),
    }
    .is_ok_and(|m| dead_by_manifest(&m, o));
    match claim::in_use_but(at, CLAIM, &over).with_context(|| what.to_string())? {
        Some(why) => bail!("{what}: {why}"),
        None => Ok(()),
    }
}

/// `check_unclaimed` of `root`, a directory or `s3://BUCKET[/PREFIX]`.
pub fn check_root_unclaimed(root: &str, what: &str) -> Result<()> {
    let at = if crate::object::is_uri(root) { At::Key(std::sync::Arc::new(crate::object::Store::open(root)?), String::new()) } else { At::Dir(root.into()) };
    check_unclaimed(&at, what)
}

/// The abstract a resume runs (`DESIGN_REVIEW.md` §3.70): the manifest's resolved dataset, the
/// only one, under the name and abstract it was written for, placed at `root` (a name declared
/// `protocol: s3` when `root` is a bucket), with an actor that does nothing. Its datasets
/// resolve to the manifest's own, so the corpus's id is unchanged.
pub fn resume_abstract(m: &Manifest, root: &str) -> Result<(String, Vec<String>)> {
    let name = m.provenance["dataset"].as_str().unwrap_or("dataset").to_string();
    let mut dataset = m.dataset.clone();
    if crate::object::is_uri(root) {
        if let Some(def) = dataset.as_object_mut() {
            def.insert("protocol".into(), json!("s3"));
        }
    }
    let mut doc = json!({
        "ast": crate::ast::AST_FLOOR,
        "name": m.provenance["abstract"].as_str().unwrap_or("resume"),
        "datasets": {name.clone(): dataset},
        "actors": {"resume": {"body": []}},
    });
    // the lowest contract version that holds what the dataset's definition uses (brief item 80)
    doc["ast"] = json!(crate::validate::lowest(&crate::ast::parse(&doc.to_string())?, crate::validate::SINCE).0);
    Ok((serde_json::to_string(&doc)?, vec![format!("{name}={root}")]))
}

/// The manifest `--grow` or `--shrink` starts from (`DESIGN_REVIEW.md` §3.70): the complete
/// corpus's, its dataset's `count` replaced by `count`, `growing` or `shrinking`, the count it
/// had in `progress.from` (what a resume of it needs to know what to remove), and the change
/// begun recorded in `provenance.resizes`.
pub fn resize_manifest(m: &Manifest, from: i64, count: i64) -> Result<Manifest> {
    let mut r = m.clone();
    let Some(def) = r.dataset.as_object_mut().filter(|d| d["layout"] != "array") else {
        bail!("an `array` does not grow or shrink");
    };
    def.insert("count".into(), json!(count));
    let grow = count > from;
    r.state = if grow { payload::STATE_GROWING } else { payload::STATE_SHRINKING }.into();
    r.progress = json!({"from": from});
    let this = json!({"op": if grow { "grow" } else { "shrink" }, "from": from, "from_id": m.id(), "to": count, "started": now_secs()});
    match r.provenance["resizes"].as_array_mut() {
        Some(a) => a.push(this),
        None => r.provenance["resizes"] = json!([this]),
    }
    Ok(r)
}

/// The runs rank 0 hands out, in the order it hands them out: the ranges of `work` cut at
/// the pattern's directories (`{id div N}`; every `FLAT_RUN` ids otherwise), each piece cut
/// again into equal parts when there are fewer pieces than `slots` (writers on every host);
/// from the top down when `desc` (a shrink).
pub fn runs_of(work: &[(i64, i64)], dirs: &DirScheme, slots: usize, desc: bool) -> Vec<(i64, i64)> {
    let per = match dirs {
        DirScheme::Div(n) => (*n).max(1),
        _ => FLAT_RUN,
    };
    let mut pieces = Vec::new();
    for &(a, b) in work {
        let mut at = a;
        while at < b {
            let end = ((at / per + 1) * per).min(b);
            pieces.push((at, end));
            at = end;
        }
    }
    if pieces.len() < slots {
        let total: i64 = pieces.iter().map(|(a, b)| b - a).sum();
        let size = ((total + slots as i64 - 1) / slots.max(1) as i64).max(1);
        pieces = pieces.into_iter().flat_map(|(a, b)| {
            let k = (b - a + size - 1) / size;
            (0..k).map(move |i| (a + (b - a) * i / k, a + (b - a) * (i + 1) / k))
        }).collect();
    }
    if desc {
        pieces.reverse();
    }
    pieces
}

/// The rank that writes the `index`-th `array` dataset (in the abstract's order, among the
/// datasets selected).
pub fn array_owner(index: usize, ranks: i64) -> i64 {
    (index as i64).rem_euclid(ranks.max(1))
}

// ---------------------------------------------------------------- the writer

/// A 4 KiB-aligned buffer of `BLOCK` bytes, for `O_DIRECT`.
struct Aligned {
    ptr: *mut u8,
    layout: Layout,
}

impl Aligned {
    fn new() -> Self {
        let layout = Layout::from_size_align(BLOCK as usize, ALIGN).expect("layout");
        let ptr = unsafe { alloc_zeroed(layout) };
        assert!(!ptr.is_null(), "allocating a {BLOCK}-byte aligned buffer");
        Aligned { ptr, layout }
    }
}

impl Deref for Aligned {
    type Target = [u8];
    fn deref(&self) -> &[u8] {
        unsafe { std::slice::from_raw_parts(self.ptr, self.layout.size()) }
    }
}

impl DerefMut for Aligned {
    fn deref_mut(&mut self) -> &mut [u8] {
        unsafe { std::slice::from_raw_parts_mut(self.ptr, self.layout.size()) }
    }
}

impl Drop for Aligned {
    fn drop(&mut self) {
        unsafe { dealloc(self.ptr, self.layout) }
    }
}

unsafe impl Send for Aligned {}

/// What one dataset's root turned out to support, learned once and shared by every thread
/// writing it: each dataset has its own (an endpoint may be another file system, one that
/// refuses `O_DIRECT` or an unaligned tail when `--root` does not), and its manifest records
/// its own `direct`.
pub struct Mode {
    /// `O_DIRECT` opens succeed here.
    direct: AtomicBool,
    /// An unaligned tail under `O_DIRECT` is refused here: pad it and truncate.
    pad_tails: AtomicBool,
    notes: Mutex<Vec<String>>,
    /// The datagen is stopping (Ctrl-C, or another host failed): claim nothing more, and
    /// leave the file in hand. One for the datagen, shared by every dataset's mode.
    halt: Arc<AtomicBool>,
}

impl Mode {
    pub fn new() -> Self {
        Self::sharing(&Arc::new(AtomicBool::new(false)))
    }
    /// A mode that stops with `halt`.
    pub fn sharing(halt: &Arc<AtomicBool>) -> Self {
        Mode { direct: AtomicBool::new(true), pad_tails: AtomicBool::new(false), notes: Mutex::new(Vec::new()), halt: halt.clone() }
    }
    pub fn direct(&self) -> bool {
        self.direct.load(Ordering::Relaxed)
    }
    pub(crate) fn halted(&self) -> bool {
        self.halt.load(Ordering::Relaxed)
    }
    fn note(&self, s: String) {
        let mut n = self.notes.lock().unwrap();
        if !n.contains(&s) {
            n.push(s);
        }
    }
    pub fn take_notes(&self) -> Vec<String> {
        std::mem::take(&mut *self.notes.lock().unwrap())
    }
}

impl Default for Mode {
    fn default() -> Self {
        Self::new()
    }
}

fn is_einval(e: &std::io::Error) -> bool {
    e.raw_os_error() == Some(libc::EINVAL)
}

/// Create (truncating) `full` for writing, with `O_DIRECT` unless this root has refused it;
/// says whether this file's descriptor is direct.
fn create(full: &Path, mode: &Mode) -> Result<(File, bool)> {
    open_for_write(full, mode, true)
}

/// Close a file written whole: a client that sends what it holds at the close says there that the
/// storage was full or failed.
fn close(f: File, full: &Path) -> Result<()> {
    crate::saved::close(f).with_context(|| format!("closing {}", full.display()))
}

/// `create`, or with `truncate` false, open `full` keeping what it holds. Its directory is
/// made only when the open says it is missing (ENOENT), so a file in a directory that is
/// there costs one `openat`, not a `mkdir` and a `statx` beside it (RC1 review, R67: each a
/// round trip on NFS).
fn open_for_write(full: &Path, mode: &Mode, truncate: bool) -> Result<(File, bool)> {
    let opened = match (open_once(full, mode, truncate), full.parent()) {
        (Err(e), Some(parent)) if e.kind() == std::io::ErrorKind::NotFound => {
            std::fs::create_dir_all(parent).with_context(|| format!("creating {}", parent.display()))?;
            open_once(full, mode, truncate)
        }
        (r, _) => r,
    };
    opened.with_context(|| format!("creating {}", full.display()))
}

fn open_once(full: &Path, mode: &Mode, truncate: bool) -> std::io::Result<(File, bool)> {
    if mode.direct() {
        match OpenOptions::new().write(true).create(true).truncate(truncate).custom_flags(libc::O_DIRECT).open(full) {
            Ok(f) => return Ok((f, true)),
            Err(e) if is_einval(&e) => {
                mode.direct.store(false, Ordering::Relaxed);
                mode.note(format!("O_DIRECT is not supported under {}: writing through the page cache", full.parent().map(|p| p.display().to_string()).unwrap_or_default()));
            }
            Err(e) => return Err(e),
        }
    }
    Ok((OpenOptions::new().write(true).create(true).truncate(truncate).open(full)?, false))
}

/// Write dataset `p`'s inventory, if it has one, at the count `count` the corpus ends at
/// (contract 0.9, `DESIGN_REVIEW.md` §3.73): rank 0, once every rank has reported, before the
/// manifest says `complete`, so an inventory is of a written corpus. Its content is positional
/// (`inventory_block_seed`), so a file's whole blocks are kept when it was written directly
/// (a strict prefix, as every datagen file) and only the rest is written; a grow extends it,
/// a shrink truncates it. An object is one upload, whole.
fn write_inventory(p: &Plan<'_, '_>, count: i64, opts: &DatagenOpts, spec: &PayloadSpec, mode: &Mode) -> Result<()> {
    let Some((path, size, _)) = p.meta.with_count(count).inventory() else { return Ok(()) };
    let (size, seed, dedupe) = (size as u64, p.meta.dataset_seed(), spec.dedupe);
    let seed_of = |blk: u64| payload::inventory_block_seed(seed, blk, dedupe);
    let mut filler = Filler::new(spec.compress);
    if let Some((store, rest)) = opts.endpoints.object(&path) {
        store.put_parts(&rest, size, crate::object::DEFAULT_PART, &mut |at, b| {
            filler.fill_range(&seed_of, at, b);
            Ok(())
        })
            .with_context(|| format!("dataset `{}`: writing its inventory {}", p.name, store.show(&rest)))?;
        return Ok(());
    }
    let full = opts.endpoints.path(&opts.root, &path);
    let (f, direct) = open_for_write(&full, mode, false)?;
    let had = f.metadata().with_context(|| format!("{}", full.display()))?.len();
    let keep = if direct { had.min(size) / BLOCK * BLOCK } else { 0 };
    f.set_len(keep).with_context(|| format!("truncating {}", full.display()))?;
    let mut buf = Aligned::new();
    write_range(&f, direct, mode, &seed_of, keep, keep, size - keep, &mut filler, &mut buf, &full)
        .with_context(|| format!("dataset `{}`: writing its inventory", p.name))?;
    f.sync_all().with_context(|| format!("flushing {}", full.display()))?;
    close(f, &full)
}

/// Write `len` bytes of content at file offset `at`, the content being logical offset
/// `logical..` of the stream `seed_of` describes, in `BLOCK` pieces. Under `O_DIRECT` an
/// unaligned tail is tried as is, then padded to `ALIGN` and the file truncated to `at + len`.
fn write_range(f: &File, direct: bool, mode: &Mode, seed_of: &dyn Fn(u64) -> u64, logical: u64, at: u64, len: u64, filler: &mut Filler, buf: &mut Aligned, what: &Path) -> Result<()> {
    let mut done = 0u64;
    while done < len {
        if mode.halted() {
            return Err(Halted.into());
        }
        let n = (len - done).min(BLOCK) as usize;
        filler.fill_range(seed_of, logical + done, &mut buf[..n]);
        write_at(f, direct, mode, buf, n, at + done, what)?;
        done += n as u64;
    }
    Ok(())
}

/// One thread's writer of whole files (a state's, `state.rs`): its aligned buffer and filler.
pub struct WholeWriter {
    buf: Aligned,
    filler: Filler,
}

impl WholeWriter {
    pub fn new(compress: u64) -> Self {
        WholeWriter { buf: Aligned::new(), filler: Filler::new(compress) }
    }

    /// Create (truncating) `full`, its directories as needed, and write its `size` bytes of
    /// the content `seed_of` describes from offset 0, as `datagen` writes a dataset's file.
    pub fn write(&mut self, full: &Path, mode: &Mode, size: u64, seed_of: &dyn Fn(u64) -> u64) -> Result<()> {
        let (f, direct) = create(full, mode)?;
        write_range(&f, direct, mode, seed_of, 0, 0, size, &mut self.filler, &mut self.buf, full)?;
        close(f, full)
    }
}

/// Write the first `n` bytes of `buf` (aligned, with room to pad `n` to `ALIGN`) at `off`;
/// only the file's last write may be unaligned.
fn write_at(f: &File, direct: bool, mode: &Mode, buf: &mut [u8], n: usize, off: u64, what: &Path) -> Result<()> {
    if direct && n % ALIGN != 0 {
        if !mode.pad_tails.load(Ordering::Relaxed) {
            match f.write_all_at(&buf[..n], off) {
                Ok(()) => return Ok(()),
                Err(e) if is_einval(&e) => {
                    mode.pad_tails.store(true, Ordering::Relaxed);
                    mode.note("unaligned tails are refused under O_DIRECT here: padded and truncated".into());
                }
                Err(e) => return Err(e).with_context(|| format!("writing {}", what.display())),
            }
        }
        let padded = (n + ALIGN - 1) / ALIGN * ALIGN;
        buf[n..padded].fill(0);
        f.write_all_at(&buf[..padded], off).with_context(|| format!("writing {}", what.display()))?;
        f.set_len(off + n as u64).with_context(|| format!("truncating {} to {}", what.display(), off + n as u64))?;
    } else {
        f.write_all_at(&buf[..n], off).with_context(|| format!("writing {}", what.display()))?;
    }
    Ok(())
}

/// Write the slots' contents that fall in `[at, end)` of an array file whose `count` slots are
/// `slot` bytes apart (`DESIGN_REVIEW.md` §3.72: a sparse file, each slot's tail unwritten),
/// `at` aligned to `BLOCK` and `end` too unless it is the file's end. Each content
/// `[c·slot, c·slot + size(c))` is the bytes of its file offset (`seed_of`), as a dense file
/// would hold them; the `ALIGN` blocks holding any content are written, `BLOCK` at a time,
/// zeros where they are not content (what a hole reads as), and the rest are left holes.
/// Returns the content bytes written.
#[allow(clippy::too_many_arguments)]
fn write_slots(f: &File, direct: bool, mode: &Mode, meta: &DsMeta<'_>, slot: u64, count: u64, seed_of: &dyn Fn(u64) -> u64, at: u64, end: u64, filler: &mut Filler, buf: &mut Aligned, what: &Path) -> Result<u64> {
    let mut content = 0u64;
    if slot == 0 || count == 0 {
        return Ok(0);
    }
    let mut runs: Vec<(usize, usize)> = Vec::new();
    let mut cs = at;
    while cs < end {
        if mode.halted() {
            return Err(Halted.into());
        }
        let ce = (cs + BLOCK).min(end);
        // the contents in this block, adjoining ones (full slots) merged
        runs.clear();
        for c in cs / slot..=((ce - 1) / slot).min(count - 1) {
            let (s, e) = (c * slot, c * slot + meta.sample_size(c as i64)? as u64);
            let (s, e) = (s.max(cs), e.min(ce));
            if s >= e {
                continue;
            }
            let (s, e) = ((s - cs) as usize, (e - cs) as usize);
            match runs.last_mut() {
                Some(r) if r.1 == s => r.1 = e,
                _ => runs.push((s, e)),
            }
        }
        let n = (ce - cs) as usize;
        if !(runs.len() == 1 && runs[0] == (0, n)) {
            buf[..n].fill(0);
        }
        for &(s, e) in &runs {
            filler.fill_range(seed_of, cs + s as u64, &mut buf[s..e]);
            content += (e - s) as u64;
        }
        // the ALIGN blocks the contents touch, adjoining ones written together
        let mut i = 0;
        while i < runs.len() {
            let a = runs[i].0 / ALIGN * ALIGN;
            let mut b = (runs[i].1 + ALIGN - 1) / ALIGN * ALIGN;
            i += 1;
            while i < runs.len() && runs[i].0 / ALIGN * ALIGN <= b {
                b = (runs[i].1 + ALIGN - 1) / ALIGN * ALIGN;
                i += 1;
            }
            let b = b.min(n);
            write_at(f, direct, mode, &mut buf[a..], b - a, cs + a as u64, what)?;
        }
        cs = ce;
    }
    Ok(content)
}

// ---------------------------------------------------------------- containers

/// A container dataset (one with a format class): its writer, the manifest's `format`, the
/// resolved `format` entry (what `aeiou-header` takes), and what the provenance records of
/// the headers.
struct Container {
    #[cfg(feature = "formats")]
    writer: crate::formats::Writer,
    format: Value,
    #[cfg_attr(not(feature = "formats"), allow(dead_code))]
    spec: Value,
    headers: Value,
}

/// The writer of a format-class dataset, from its resolved definition.
fn container(name: &str, resolved: &Value) -> Result<Container> {
    let fmt = &resolved["format"];
    #[cfg(feature = "formats")]
    {
        let writer = crate::formats::Writer::from_format(name, fmt)?;
        let format = json!({"class": fmt["class"], "reader": fmt["reader"], "version": fmt["version"], "writer": writer.library()});
        Ok(Container { writer, format, spec: fmt.clone(), headers: Value::Null })
    }
    #[cfg(not(feature = "formats"))]
    bail!(
        "dataset `{name}` is a `{}` container: this build of aeiou has no container writers (the cargo feature `formats`, a default feature, adds TFRecord, WebDataset, HDF5, and Parquet; this build left it out)",
        fmt["class"].as_str().unwrap_or("?")
    )
}

/// Rank 0, before the gate: every header a container needs, from `aeiou-header`, set on its
/// writer and returned for `Start` to carry to every rank (`{dataset: {rows: hex}}`; null
/// when no dataset needs one).
#[cfg_attr(not(feature = "formats"), allow(unused_variables))]
fn make_headers(plans: &mut [Plan<'_, '_>], log: &mut impl Write) -> Result<Value> {
    #[cfg(feature = "formats")]
    {
        let mut share = serde_json::Map::new();
        let mut tool = None;
        for p in plans.iter_mut() {
            let Some(c) = p.container.as_mut() else { continue };
            let DsMeta::Files { count, spf, .. } = p.meta else { continue };
            let rows = c.writer.header_rows(*count, *spf);
            if rows.is_empty() {
                continue;
            }
            if tool.is_none() {
                tool = Some(crate::formats::header_tool()?);
            }
            let tool = tool.as_ref().unwrap();
            let got = crate::formats::run_header_tool(tool, &c.spec, &rows).with_context(|| format!("dataset `{}`", p.name))?;
            writeln!(log, "dataset {}: {} header(s) from {}", p.name, got.len(), tool.display())?;
            share.insert(p.name.to_string(), Value::Object(got.iter().map(|(n, h)| (n.to_string(), json!(crate::formats::hex(h)))).collect()));
            set_headers(c, got);
        }
        Ok(if share.is_empty() { Value::Null } else { Value::Object(share) })
    }
    #[cfg(not(feature = "formats"))]
    Ok(Value::Null)
}

/// Every other rank, after the gate: the headers rank 0 sent with `Start`.
#[cfg_attr(not(feature = "formats"), allow(unused_variables))]
fn take_headers(plans: &mut [Plan<'_, '_>], shared: &Value) -> Result<()> {
    #[cfg(feature = "formats")]
    for p in plans.iter_mut() {
        let Some(c) = p.container.as_mut() else { continue };
        let DsMeta::Files { count, spf, .. } = p.meta else { continue };
        let rows = c.writer.header_rows(*count, *spf);
        if rows.is_empty() {
            continue;
        }
        let mut got = BTreeMap::new();
        for n in rows {
            let hex = shared[p.name][n.to_string()].as_str().ok_or_else(|| anyhow::anyhow!("dataset `{}`: rank 0 sent no header for {n} rows", p.name))?;
            got.insert(n, crate::formats::unhex(hex)?);
        }
        set_headers(c, got);
    }
    Ok(())
}

#[cfg(feature = "formats")]
fn set_headers(c: &mut Container, got: BTreeMap<i64, Vec<u8>>) {
    use sha2::Digest;
    c.headers = json!({"tool": "aeiou-header", "sha256": got.iter().map(|(n, h)| (n.to_string(), json!(format!("{:x}", sha2::Sha256::digest(h))))).collect::<serde_json::Map<_, _>>()});
    c.writer.set_headers(got);
}

/// Write container file `file` to `path` (relative to its place), checked against the size
/// its layout predicts; returns the bytes written.
#[cfg_attr(not(feature = "formats"), allow(unused_variables))]
fn write_container(c: &Container, meta: &DsMeta<'_>, file: i64, seed_of: &dyn Fn(u64) -> u64, filler: &mut Filler, buf: &mut Aligned, path: &str, opts: &DatagenOpts, mode: &Mode) -> Result<u64> {
    #[cfg(feature = "formats")]
    {
        let size = meta.file_size(file)? as u64;
        let mut stream = crate::formats::Stream::new(&c.writer, meta, file, seed_of, filler)?;
        let drift = |at: u64, what: &str| anyhow::anyhow!("{what}: the writer made {at} bytes, the layout predicts {size}: the format class's layout does not match its writer");
        if let Some((store, rest)) = opts.endpoints.object(path) {
            // checked part by part, the end included, before the upload completes: a writer
            // that drifts from the layout, or a stop, aborts it, so no object is left that a
            // resume would take for whole (one is a whole file when it is there)
            store.put_parts(&rest, size, crate::object::DEFAULT_PART, &mut |at, b| {
                if mode.halted() {
                    return Err(Halted.into());
                }
                if stream.read(b)? != b.len() || at + b.len() as u64 == size && stream.read(&mut [0u8; 1])? != 0 {
                    return Err(drift(stream.pos(), path));
                }
                Ok(())
            })?;
            return Ok(size);
        }
        let full = opts.endpoints.path(&opts.root, path);
        let (f, direct) = create(&full, mode)?;
        loop {
            if mode.halted() {
                return Err(Halted.into());
            }
            let n = stream.read(&mut buf[..BLOCK as usize])?;
            if n == 0 {
                break;
            }
            let at = stream.pos() - n as u64;
            if at + n as u64 > size {
                return Err(drift(stream.pos(), &full.display().to_string()));
            }
            write_at(&f, direct, mode, buf, n, at, &full)?;
        }
        if stream.pos() != size {
            return Err(drift(stream.pos(), &full.display().to_string()));
        }
        close(f, &full)?;
        Ok(size)
    }
    #[cfg(not(feature = "formats"))]
    bail!("no container writers in this build")
}

/// The flush of the filesystem holding a directory (what `O_DIRECT` left to the page cache, the
/// metadata), through a descriptor opened before what it flushes is written: a write the storage
/// loses after it was taken is told once to each descriptor open by then, and to one opened later
/// only if no other was told before (RC4 review).
pub struct Flush {
    d: File,
    dir: PathBuf,
}

impl Flush {
    pub fn open(dir: &Path) -> Result<Flush> {
        Ok(Flush { d: File::open(dir).with_context(|| format!("opening {}", dir.display()))?, dir: dir.to_path_buf() })
    }

    pub fn sync(&self) -> Result<()> {
        if unsafe { libc::syncfs(self.d.as_raw_fd()) } != 0 {
            let e = std::io::Error::last_os_error();
            // not every filesystem has it; `sync` is the fallback
            if e.raw_os_error() != Some(libc::ENOSYS) {
                return Err(e).with_context(|| format!("syncfs {}", self.dir.display()));
            }
            unsafe { libc::sync() };
        }
        Ok(())
    }
}

/// A plan's flushes, one at a time.
#[derive(Default)]
struct Flushes {
    /// None for an object dataset.
    at: Option<Flush>,
    /// A flush failed: a write was lost and which is not said, so nothing this rank wrote of the
    /// dataset counts, whatever a later flush answers (the error is told once).
    lost: Option<String>,
    /// Everything is written and flushed: a window flushes no more.
    over: bool,
}

// ---------------------------------------------------------------- the plan

/// What this rank writes of one dataset.
enum Share {
    /// Runs of a `files` dataset's ids, claimed from rank 0's queue.
    Files,
    /// The whole `array` file.
    Array,
    /// Nothing: an `array` dataset another rank owns.
    Other { owner: i64 },
}

struct Plan<'m, 'a> {
    meta: &'m DsMeta<'a>,
    name: &'a str,
    root: PathBuf,
    /// The store and root key of an object dataset.
    object: Option<(Arc<crate::object::Store>, String)>,
    /// The writer of a format-class dataset.
    container: Option<Container>,
    share: Share,
    /// The rank that writes an `array` dataset.
    owner: Option<i64>,
    /// A resumed object dataset: the keys already there (one `LIST`), each a whole object,
    /// since an upload that did not complete leaves none.
    present: std::collections::HashSet<String>,
    /// Every rank's ids, before any has said anything: `[0, files)`, a resume's unfinished
    /// ranges, a grow's or shrink's ids from the first that changes (an array file is id 0).
    work: Vec<(i64, i64)>,
    /// Claimed and done from the top down (a shrink).
    desc: bool,
    /// Rank 0 (and the one host): the queue of runs every rank claims from.
    queue: Option<Mutex<Queue>>,
    /// Rank 0: the manifest last written, and the claim mark, under one lock.
    book: Mutex<Book>,
    /// Files and bytes written and flushed before this datagen, by the one it resumes (a grow
    /// or shrink: what the corpus keeps).
    before: (u64, u64),
    /// A grow or shrink: the count the corpus had.
    from: Option<i64>,
    /// What every manifest's progress carries: `from`, `settle`.
    carry: serde_json::Map<String, Value>,
    /// The count whose names may be on storage past this one's (a shrink's old count, a
    /// settle's asked one): an id's names under it that this count lacks are removed.
    remove: Option<DsMeta<'a>>,
    /// Rank 0, a `chunked` dataset written upward: its files at this count (every id's
    /// `chunks`), so the progress line counts files as the summary does, not ids (RC1 review,
    /// R69); otherwise an id is a file.
    objects: Option<u64>,
    track: Track,
    flushes: Mutex<Flushes>,
    /// What this dataset's root supports.
    mode: Mode,
}

/// Rank 0's queue of one dataset's runs (`DESIGN_REVIEW.md` §3.70): handed out in order, to
/// its own writers directly and to the other ranks' over the coordinator.
struct Queue {
    runs: Vec<(i64, i64)>,
    next: usize,
    /// The runs granted to each rank, in the order granted (to another rank, sent).
    grants: Vec<Vec<(i64, i64)>>,
    /// The claim boundary before the first run: the start of the work, or a resume's
    /// manifest's; none when that manifest never recorded one, and then none is recorded.
    claimed0: Option<i64>,
    /// How many runs past a grant the mark moves when the grant reaches beyond it.
    step: usize,
}

#[derive(Default)]
struct Book {
    /// The manifest as rank 0 last wrote it, which a mark is written into.
    last: Option<Manifest>,
    /// `claimed_to`: no run reaching past it has been handed out, by this datagen or an
    /// earlier one of this corpus.
    mark: Option<i64>,
}

/// What this rank has written of one dataset, kept by its writers and read every
/// `--progress-secs` (`DESIGN_REVIEW.md` §3.70). A writer does its run in id order (from the
/// top down in a shrink), so what is not done is, per writer, the rest of its run.
#[derive(Default)]
struct Track {
    files: AtomicU64,
    bytes: AtomicU64,
    claims: Mutex<Claims>,
    /// Of `files` and `bytes`: the objects a resume found already in the store, which count
    /// toward the dataset's totals and not toward what this datagen wrote.
    found_files: AtomicU64,
    found_bytes: AtomicU64,
    /// The array file is written.
    whole: AtomicBool,
    /// The array file's 64 MiB pieces, and those written: the progress line's share of a file
    /// that counts once whole.
    pieces: AtomicU64,
    pieces_done: AtomicU64,
    /// Names removed (a shrink, a settle).
    removed: AtomicU64,
}

#[derive(Default)]
struct Claims {
    /// Each writer's run `[a, b)` and where it is (the first id not yet done; from the top
    /// down, the end of those not yet done), which the writer moves under its lock together
    /// with the counts, so a window reads a file as done and counted, or as neither.
    slots: Vec<(i64, i64, Arc<Mutex<i64>>)>,
    /// Runs this rank took from the queue itself (rank 0, the one host).
    taken: u64,
}

/// Objects removed in one request.
const DELETE_BATCH: usize = 1000;

impl Plan<'_, '_> {
    /// An object already in the store, which a resume does not send again but counts, as a
    /// directory resume counts the file it writes again.
    fn present(&self, opts: &DatagenOpts, path: &str) -> bool {
        !self.present.is_empty() && opts.endpoints.object(path).is_some_and(|(_, rest)| self.present.contains(&rest))
    }

    /// `x` lies past `than` in the order of the work.
    fn past(&self, x: i64, than: i64) -> bool {
        if self.desc { x < than } else { x > than }
    }

    /// The far end of a run in the order of the work.
    fn far(&self, (a, b): (i64, i64)) -> i64 {
        if self.desc { a } else { b }
    }

    /// The claim boundary: every id of the work on the near side of it has been handed out.
    fn claimed(&self, q: &Queue) -> Option<i64> {
        let c0 = q.claimed0?;
        Some(match q.next.checked_sub(1) {
            None => c0,
            Some(i) if self.past(self.far(q.runs[i]), c0) => self.far(q.runs[i]),
            Some(_) => c0,
        })
    }

    /// Rank 0: hand rank `rank` the next run (none when the queue is empty or the datagen is
    /// stopping), first moving the claim mark `step` runs past it, and writing it into the
    /// manifest, when the run reaches beyond the mark.
    fn take(&self, rank: i64, halted: bool) -> Result<Option<(i64, i64)>> {
        let mut q = self.queue.as_ref().expect("rank 0's queue").lock().unwrap();
        if halted || q.next >= q.runs.len() {
            return Ok(None);
        }
        let run = q.runs[q.next];
        let mut b = self.book.lock().unwrap();
        if b.mark.map_or(true, |m| self.past(self.far(run), m)) {
            let to = self.far(q.runs[(q.next + q.step).min(q.runs.len() - 1)]);
            b.mark = Some(to);
            if let Some(m) = b.last.as_mut() {
                m.progress["claimed_to"] = json!(to);
                m.progress["updated"] = json!(now_f64());
                write_manifest(self, m)?;
            }
        }
        drop(b);
        q.next += 1;
        q.grants[rank as usize].push(run);
        Ok(Some(run))
    }

    /// Writer `w`'s next run, set in its slot: from the queue (rank 0, the one host), or from
    /// rank 0 over the coordinator with one claim ahead, so the round trip overlaps a run.
    fn claim(&self, w: usize, ahead: &mut Option<u64>, tcp: Option<&Tcp>, mode: &Mode) -> Result<Option<(i64, i64, Arc<Mutex<i64>>)>> {
        let set = |c: &mut Claims, (a, b): (i64, i64)| {
            let cursor = c.slots[w].2.clone();
            *cursor.lock().unwrap() = if self.desc { b } else { a };
            c.slots[w].0 = a;
            c.slots[w].1 = b;
            (a, b, cursor)
        };
        if self.queue.is_some() {
            let mut c = self.track.claims.lock().unwrap();
            let Some(run) = self.take(0, mode.halted())? else { return Ok(None) };
            c.taken += 1;
            return Ok(Some(set(&mut c, run)));
        }
        let Some(t) = tcp else { bail!("dataset `{}`: no queue and no coordinator", self.name) };
        let ticket = match ahead.take() {
            Some(k) => k,
            None => t.claim(self.name)?,
        };
        t.wait_grant(ticket)?;
        let got = {
            let mut c = self.track.claims.lock().unwrap();
            t.take_grant(ticket).flatten().map(|run| set(&mut c, run))
        };
        if got.is_some() && !mode.halted() {
            *ahead = Some(t.claim(self.name)?);
        }
        Ok(got)
    }

    /// This rank's note on the dataset: the ids not yet done of the runs it holds (an array
    /// file is id 0), how many runs it has received (`seen`: rank 0 counts the ones it sent
    /// after them as not done), and the files and bytes of the rest (and of those bytes, those
    /// of the objects a resume found already in the store), read together: every writer's lock is
    /// held while its cursor and the counts are read, and an array file counts once whole
    /// (until then `live`: its bytes so far and the part written, for the progress line alone).
    /// Once a flush has failed, nothing: no run received, so every one granted is not done.
    fn note(&self, tcp: Option<&Tcp>) -> Value {
        if self.flushes.lock().unwrap().lost.is_some() {
            let v: &[(i64, i64)] = if matches!(self.share, Share::Array) { &[(0, 1)] } else { &[] };
            return json!({"unfinished": ranges_json(v), "seen": 0, "files": 0, "bytes": 0, "found_bytes": 0});
        }
        let mut v = Vec::new();
        let mut seen = 0u64;
        let mut live = Value::Null;
        let counts = || (self.track.files.load(Ordering::Relaxed), self.track.bytes.load(Ordering::Relaxed), self.track.found_bytes.load(Ordering::Relaxed));
        let (files, bytes, found) = match self.share {
            Share::Other { .. } => (0, 0, 0),
            Share::Array => {
                if self.track.whole.load(Ordering::Acquire) {
                    counts()
                } else {
                    v.push((0, 1));
                    let (done, of) = (self.track.pieces_done.load(Ordering::Relaxed), self.track.pieces.load(Ordering::Relaxed));
                    live = json!({"bytes": self.track.bytes.load(Ordering::Relaxed), "part": if of > 0 { done as f64 / of as f64 } else { 0.0 }});
                    (0, 0, 0)
                }
            }
            Share::Files => {
                let c = self.track.claims.lock().unwrap();
                let held: Vec<_> = c.slots.iter().map(|(a, b, cursor)| (*a, *b, cursor.lock().unwrap())).collect();
                for (a, b, at) in &held {
                    v.push(if self.desc { (*a, **at) } else { (**at, *b) });
                }
                seen = match (tcp, &self.queue) {
                    (Some(t), None) => {
                        let (n, untaken) = t.grant_book(self.name);
                        v.extend(untaken);
                        n
                    }
                    _ => c.taken,
                };
                counts()
            }
        };
        let mut n = json!({"unfinished": ranges_json(&merge_ranges(v)), "seen": seen, "files": files, "bytes": bytes, "found_bytes": found});
        if !live.is_null() {
            n["live"] = live;
        }
        n
    }
}

/// Sorted, with touching and overlapping ranges joined.
fn merge_ranges(mut v: Vec<(i64, i64)>) -> Vec<(i64, i64)> {
    v.retain(|(a, b)| a < b);
    v.sort();
    let mut out: Vec<(i64, i64)> = Vec::new();
    for (a, b) in v {
        match out.last_mut() {
            Some(l) if a <= l.1 => l.1 = l.1.max(b),
            _ => out.push((a, b)),
        }
    }
    out
}

/// What rank `r` is to write of an `array` dataset, before it has said anything.
fn share_of(p: &Plan<'_, '_>, r: i64) -> Vec<(i64, i64)> {
    if p.owner == Some(r) {
        p.work.clone()
    } else {
        Vec::new()
    }
}

fn ranges_json(v: &[(i64, i64)]) -> Value {
    Value::Array(v.iter().map(|(a, b)| json!([a, b])).collect())
}

fn ranges_of(v: &Value) -> Vec<(i64, i64)> {
    v.as_array().into_iter().flatten().filter_map(|x| Some((x[0].as_i64()?, x[1].as_i64()?))).collect()
}

/// The names of file `id`: its chunks', or its own.
fn names(meta: &DsMeta<'_>, id: i64) -> Result<Vec<String>> {
    if id >= meta.files() {
        return Ok(Vec::new());
    }
    match meta {
        DsMeta::Files { chunk: Some(_), .. } => (0..meta.chunks(id)?).map(|k| Ok(meta.file_path(id, Some(k))?.to_string())).collect(),
        _ => Ok(vec![meta.file_path(id, None)?.to_string()]),
    }
}

/// The objects file `id` is: its chunks, or one.
fn objects_of(meta: &DsMeta<'_>, id: i64) -> Result<u64> {
    match meta {
        DsMeta::Files { chunk: Some(_), .. } => Ok(meta.chunks(id)? as u64),
        _ => Ok(1),
    }
}

/// Remove `dir` and each parent up to `top`, which this datagen created, while they are empty.
pub(crate) fn unmake(dir: &Path, top: &Path) {
    for d in dir.ancestors().take_while(|d| d.starts_with(top)) {
        match std::fs::remove_dir(d) {
            Err(e) if e.kind() != std::io::ErrorKind::NotFound => break,
            _ => {}
        }
    }
}

/// Remove `dir` and each parent below `root` while they are empty.
fn prune(dir: &Path, root: &Path) {
    let mut d = dir;
    while d != root && d.starts_with(root) && std::fs::remove_dir(d).is_ok() {
        match d.parent() {
            Some(p) => d = p,
            None => break,
        }
    }
}

struct Written {
    /// Written (sent) by this datagen.
    files: u64,
    bytes: u64,
    /// Found already in the store by a resume, and not sent again.
    found: (u64, u64),
    started: u64,
    finished: u64,
    elapsed: Duration,
}

/// Write this rank's share of one dataset: a `files` dataset's runs as they are claimed, each
/// id in order removing the names the count does not have (`DESIGN_REVIEW.md` §3.70: a
/// shrink's, a settle's; a directory that leaves empty goes too, so the tree is a fresh
/// datagen's) and writing the file when the count has it. A name already gone is no error,
/// so a resume removes again; objects go in batches of `DELETE_BATCH`, sent at the end of a
/// run, which counts as done only then. `tcp`: another rank's coordinator, which it claims
/// through.
fn write_share(plan: &Plan<'_, '_>, opts: &DatagenOpts, spec: &PayloadSpec, mode: &Mode, tcp: Option<&Tcp>) -> Result<Written> {
    let name = plan.name;
    let meta = plan.meta;
    let track = &plan.track;
    let started = Instant::now();
    let start_secs = now_secs();
    let writers = opts.writers.max(1);
    let seed = meta.dataset_seed();
    let dedupe = spec.dedupe;
    let failed = Arc::new(AtomicBool::new(false));
    let errors: Mutex<Vec<anyhow::Error>> = Mutex::new(Vec::new());
    let fail = |e: anyhow::Error| {
        errors.lock().unwrap().push(e);
        failed.store(true, Ordering::Relaxed);
    };
    let (files0, bytes0) = (track.files.load(Ordering::Relaxed), track.bytes.load(Ordering::Relaxed));
    let found0 = (track.found_files.load(Ordering::Relaxed), track.found_bytes.load(Ordering::Relaxed));
    match (&plan.share, meta) {
        (Share::Other { .. }, _) => {}
        (Share::Files, DsMeta::Files { spf, chunk, count, .. }) => {
            let total: i64 = plan.work.iter().map(|(a, b)| b - a).sum();
            let nthreads = writers.min(total.max(0) as usize);
            if nthreads > 0 {
                track.claims.lock().unwrap().slots = (0..nthreads).map(|_| (0, 0, Arc::new(Mutex::new(0)))).collect();
                // removals into a bucket are batched: the run counts once its batch is sent
                let hold = plan.remove.is_some() && plan.object.is_some();
                std::thread::scope(|s| {
                    for w in 0..nthreads {
                        let fail = &fail;
                        let failed = &failed;
                        let body = move || {
                            // a stop, or another writer's failure
                            crate::object::stop_with(mode.halt.clone());
                            crate::object::stop_with(failed.clone());
                            let mut filler = Filler::new(spec.compress);
                            let mut units = payload::Units::new(dedupe, *spf == 1);
                            let mut buf = Aligned::new();
                            let mut ahead = None;
                            loop {
                                if failed.load(Ordering::Relaxed) || mode.halted() {
                                    break;
                                }
                                let (a, b, cursor) = match plan.claim(w, &mut ahead, tcp, mode) {
                                    Ok(Some(x)) => x,
                                    Ok(None) => break,
                                    Err(e) => {
                                        fail(e);
                                        break;
                                    }
                                };
                                let mut batch: Vec<String> = Vec::new();
                                let mut held = (0u64, 0u64);
                                let mut held_found = (0u64, 0u64);
                                let mut last_dir: Option<PathBuf> = None;
                                let mut whole = true;
                                let ids: Box<dyn Iterator<Item = i64>> = if plan.desc { Box::new((a..b).rev()) } else { Box::new(a..b) };
                                for file in ids {
                                    if mode.halted() {
                                        whole = false;
                                        break;
                                    }
                                    // this file's objects and bytes, counted when it is whole, and of
                                    // them those found already in the store
                                    let mut got = (0u64, 0u64);
                                    let mut found = (0u64, 0u64);
                                    let r: Result<()> = (|| {
                                        if let Some(rm) = &plan.remove {
                                            let keep = names(meta, file)?;
                                            for path in names(rm, file)?.into_iter().filter(|n| !keep.contains(n)) {
                                                if let Some((_, rest)) = opts.endpoints.object(&path) {
                                                    batch.push(rest);
                                                    continue;
                                                }
                                                let full = opts.endpoints.path(&opts.root, &path);
                                                match std::fs::remove_file(&full) {
                                                    Ok(()) => {
                                                        track.removed.fetch_add(1, Ordering::Relaxed);
                                                    }
                                                    Err(e) if e.kind() == std::io::ErrorKind::NotFound => {}
                                                    Err(e) => return Err(e).with_context(|| format!("removing {}", full.display())),
                                                }
                                                let dir = full.parent().map(Path::to_path_buf);
                                                if dir != last_dir {
                                                    if let Some(d) = last_dir.take() {
                                                        prune(&d, &plan.root);
                                                    }
                                                    last_dir = dir;
                                                }
                                            }
                                        }
                                        if file * spf >= *count {
                                            return Ok(());
                                        }
                                        let size = meta.file_size(file)? as u64;
                                        let unit = units.unit(file as u64, |i| meta.size_draw(i as i64))?;
                                        let seed_of = |blk: u64| payload::file_block_seed(seed, unit, blk);
                                        if let Some(c) = &plan.container {
                                            let path = meta.file_path(file, None)?.to_string();
                                            // an object already there counts toward the totals (a
                                            // directory resume writes it again), so they hold every file
                                            // once, and not toward what this datagen wrote
                                            if plan.present(opts, &path) {
                                                got = (1, size);
                                                found = got;
                                                return Ok(());
                                            }
                                            got = (1, write_container(c, meta, file, &seed_of, &mut filler, &mut buf, &path, opts, mode)?);
                                            return Ok(());
                                        }
                                        let objects: Vec<(String, u64, u64)> = match chunk {
                                            None => vec![(meta.file_path(file, None)?.to_string(), 0, size)],
                                            Some(c) => {
                                                let c = *c as u64;
                                                (0..meta.chunks(file)?).map(|k| Ok((meta.file_path(file, Some(k))?.to_string(), k as u64 * c, meta.chunk_size(file, k)? as u64))).collect::<Result<_>>()?
                                            }
                                        };
                                        for (path, logical, len) in objects {
                                            if plan.present(opts, &path) {
                                                got = (got.0 + 1, got.1 + len);
                                                found = (found.0 + 1, found.1 + len);
                                                continue;
                                            }
                                            if let Some((store, rest)) = opts.endpoints.object(&path) {
                                                store.put_parts(&rest, len, crate::object::DEFAULT_PART, &mut |at, b| {
                                                    // a stop between parts aborts the upload: no object
                                                    if mode.halted() {
                                                        return Err(Halted.into());
                                                    }
                                                    filler.fill_range(&seed_of, logical + at, b);
                                                    Ok(())
                                                })?;
                                                got = (got.0 + 1, got.1 + len);
                                                continue;
                                            }
                                            let full = opts.endpoints.path(&opts.root, &path);
                                            let (f, direct) = create(&full, mode)?;
                                            write_range(&f, direct, mode, &seed_of, logical, 0, len, &mut filler, &mut buf, &full)?;
                                            close(f, &full)?;
                                            got = (got.0 + 1, got.1 + len);
                                        }
                                        Ok(())
                                    })();
                                    if let Err(e) = r {
                                        // a file left because the datagen is stopping is not done, and no failure
                                        if !left(&e) {
                                            fail(e);
                                        }
                                        whole = false;
                                        break;
                                    }
                                    if hold {
                                        held = (held.0 + got.0, held.1 + got.1);
                                        held_found = (held_found.0 + found.0, held_found.1 + found.1);
                                        continue;
                                    }
                                    let mut at = cursor.lock().unwrap();
                                    track.found_files.fetch_add(found.0, Ordering::Relaxed);
                                    track.found_bytes.fetch_add(found.1, Ordering::Relaxed);
                                    track.files.fetch_add(got.0, Ordering::Relaxed);
                                    track.bytes.fetch_add(got.1, Ordering::Relaxed);
                                    *at = if plan.desc { file } else { file + 1 };
                                }
                                if let Some(d) = last_dir {
                                    prune(&d, &plan.root);
                                }
                                if hold && whole {
                                    let sent = (|| -> Result<()> {
                                        if let Some((store, _)) = &plan.object {
                                            for keys in batch.chunks(DELETE_BATCH) {
                                                store.delete_all(keys)?;
                                                track.removed.fetch_add(keys.len() as u64, Ordering::Relaxed);
                                            }
                                        }
                                        Ok(())
                                    })();
                                    if let Err(e) = sent {
                                        if !left(&e) {
                                            fail(e);
                                        }
                                        break;
                                    }
                                    let mut at = cursor.lock().unwrap();
                                    track.found_files.fetch_add(held_found.0, Ordering::Relaxed);
                                    track.found_bytes.fetch_add(held_found.1, Ordering::Relaxed);
                                    track.files.fetch_add(held.0, Ordering::Relaxed);
                                    track.bytes.fetch_add(held.1, Ordering::Relaxed);
                                    *at = if plan.desc { a } else { b };
                                }
                            }
                        };
                        // one that cannot be started, or that panics, stops the others
                        if let Err(e) = thread_in(s, "a writer", move || caught(body).unwrap_or_else(fail)) {
                            fail(e);
                            break;
                        }
                    }
                });
            }
        }
        (Share::Array, DsMeta::Array { count, slot, .. }) => {
            let path = meta.file_path(0, None)?.to_string();
            let full = opts.endpoints.path(&opts.root, &path);
            let size = meta.file_size(0)? as u64;
            let (count, slot) = (*count as u64, *slot as u64);
            let (f, direct) = create(&full, mode)?;
            // the slots' tails, and a last slot's that is empty, are holes
            f.set_len(size).with_context(|| format!("sizing {}", full.display()))?;
            let pieces = (size + REGIONS_PIECE - 1) / REGIONS_PIECE;
            track.pieces.store(pieces, Ordering::Relaxed);
            let next = AtomicU64::new(0);
            let nthreads = writers.min(pieces.max(1) as usize);
            let seed_of = |blk: u64| payload::array_block_seed(seed, blk, dedupe);
            let left = AtomicBool::new(false);
            std::thread::scope(|s| {
                let fail = &fail;
                for _ in 0..nthreads {
                    let body = || {
                        let mut filler = Filler::new(spec.compress);
                        let mut buf = Aligned::new();
                        loop {
                            if failed.load(Ordering::Relaxed) {
                                break;
                            }
                            let p = next.fetch_add(1, Ordering::Relaxed);
                            if p >= pieces {
                                break;
                            }
                            let at = p * REGIONS_PIECE;
                            let len = (size - at).min(REGIONS_PIECE);
                            match write_slots(&f, direct, mode, meta, slot, count, &seed_of, at, at + len, &mut filler, &mut buf, &full) {
                                Ok(n) => {
                                    track.bytes.fetch_add(n, Ordering::Relaxed);
                                    track.pieces_done.fetch_add(1, Ordering::Relaxed);
                                }
                                Err(e) => {
                                    if e.is::<Halted>() {
                                        left.store(true, Ordering::Relaxed);
                                    } else {
                                        fail(e);
                                    }
                                    break;
                                }
                            }
                        }
                    };
                    if let Err(e) = thread_in(s, "a writer", move || caught(body).unwrap_or_else(fail)) {
                        fail(e);
                        break;
                    }
                }
            });
            if let Err(e) = close(f, &full) {
                fail(e);
            }
            if !failed.load(Ordering::Relaxed) && !left.load(Ordering::Relaxed) {
                track.files.fetch_add(1, Ordering::Relaxed);
                track.whole.store(true, Ordering::Release);
            }
        }
        _ => bail!("dataset `{name}`: the plan does not match the dataset kind"),
    }
    if let Some(e) = errors.into_inner().unwrap().into_iter().next() {
        let named = e.to_string().starts_with(&format!("dataset `{name}`"));
        return Err(if named { e } else { e.context(format!("dataset `{name}`")) });
    }
    let found = (track.found_files.load(Ordering::Relaxed) - found0.0, track.found_bytes.load(Ordering::Relaxed) - found0.1);
    Ok(Written {
        files: track.files.load(Ordering::Relaxed) - files0 - found.0,
        bytes: track.bytes.load(Ordering::Relaxed) - bytes0 - found.1,
        found,
        started: start_secs,
        finished: now_secs(),
        elapsed: started.elapsed(),
    })
}

/// The command that finishes the corpus of `m`, unfinished, at `at`, and whether `--settle` has
/// something to keep there (RC5: it was named for an array's one file, and where no file was recorded,
/// and then refused).
fn goes_on(m: &Manifest, at: &str) -> (String, bool) {
    let resume = format!("`aeiou datagen --resume {at}` finishes ");
    let settles = m.dataset["layout"] != "array" && (m.progress["claimed"].as_i64().unwrap_or(0) > 0 || !m.progress["from"].is_null());
    (resume, settles)
}

/// A root that is not empty because a datagen there did not finish (its manifest is not
/// `complete`): refused with the ways to finish it, not with "remove it first" alone.
/// One that is complete and the very dataset asked for (`want`) is said to be.
fn unfinished_corpus(name: &str, root: &str, m: Option<Manifest>, want: &Value) -> Result<()> {
    match m {
        Some(m) if m.state == payload::STATE_COMPLETE && payload::same(&m.dataset, want) => {
            bail!("dataset `{name}`: {root} is not empty: it holds this dataset, complete, so there is nothing to write; datasets are read-only, remove it first to have it written again")
        }
        Some(m) if m.state != payload::STATE_COMPLETE => {
            let (resume, settles) = goes_on(&m, root);
            let settle = if settles { format!(", `--settle {root}` keeps what it reached") } else { String::new() };
            bail!("dataset `{name}`: {root} holds a corpus a datagen did not finish (its manifest is `{}`): {resume}it{settle}, or remove it first", m.state)
        }
        _ => Ok(()),
    }
}

/// A payload as an error message names it.
fn payload_line(p: &PayloadSpec) -> String {
    format!("{} {} ({}, block {}, dedupe {}, compress {})", p.generator, p.version, p.wrapper, p.block, p.dedupe, p.compress)
}

/// One rank's part of one dataset, as sent to rank 0 (`Done`) and recorded in the manifest.
fn part_json(rank: i64, host: &str, w: &Written, mode: &Mode) -> Value {
    // how this host wrote the dataset's root: with `O_DIRECT`, and its unaligned tails padded
    // and truncated
    let mut v = json!({"rank": rank, "host": host, "direct": mode.direct(), "pad_tails": mode.pad_tails.load(Ordering::Relaxed), "files_written": w.files, "bytes_written": w.bytes, "started": w.started, "finished": w.finished});
    // a resume's objects found already in the store, which only the totals count
    if w.found.0 > 0 {
        v["files_found"] = json!(w.found.0);
        v["bytes_found"] = json!(w.found.1);
    }
    v
}

/// What the manifests say about the datasets, the same in every write: the normative part
/// and the provenance known at the start.
struct Base {
    params_json: Value,
    host: String,
}

impl Base {
    fn manifest(&self, loaded: &crate::Loaded, cfg: &Config, spec: &PayloadSpec, p: &Plan<'_, '_>, ranks: i64, started: u64) -> Result<Manifest> {
        let mut m = Manifest {
            manifest_version: payload::MANIFEST_VERSION,
            state: payload::STATE_WRITING.into(),
            dataset: payload::resolved_dataset(&loaded.doc, p.name, cfg)?,
            payload: spec.clone(),
            format: p.container.as_ref().map(|c| c.format.clone()),
            provenance: json!({
                "abstract": loaded.ast.name,
                "dataset": p.name,
                "ast_sha256": loaded.sha256,
                "params": self.params_json,
                "param_files": cfg.sets.iter().map(|s| json!({"path": s.path, "sha256": s.sha256})).collect::<Vec<_>>(),
                "datagen": format!("aeiou {}", env!("CARGO_PKG_VERSION")),
                "host": self.host,
                "ranks": ranks,
                "started": started,
            }),
            progress: Value::Null,
        };
        if let Some(c) = p.container.as_ref().filter(|c| !c.headers.is_null()) {
            m.provenance["headers"] = c.headers.clone();
        }
        // a ratio that does not divide 4096 is made as the nearest a piece holds: what the
        // bytes have, beside the ratio asked (the payload's, unchanged, so is the id)
        let made = payload::achieved_compress(spec.compress);
        if made != spec.compress as f64 {
            m.provenance["compress_achieved"] = json!(made);
        }
        Ok(m)
    }
}

fn write_manifest(p: &Plan<'_, '_>, m: &Manifest) -> Result<()> {
    match &p.object {
        Some((store, rest)) => m.write_object(store, rest).map(|_| ()),
        None => m.write(&p.root).map(|_| ()),
    }
    .with_context(|| format!("dataset `{}`: writing its manifest", p.name))
}

/// Whether an `array`'s records may be shorter than their slots.
fn gaps(meta: &DsMeta<'_>) -> bool {
    match meta {
        DsMeta::Array { slot, size: crate::eval::RDist::Const(v), .. } => !v.as_int().is_ok_and(|n| n == *slot),
        DsMeta::Array { .. } => true,
        DsMeta::Files { .. } => false,
    }
}

/// Rank 0's manifests as they were before this datagen, which wrote no file: the corpus's
/// `original`, or none.
fn take_back(plans: &[Plan<'_, '_>], original: Option<&Manifest>) {
    for p in plans {
        let _ = match (original, &p.object) {
            (Some(m), _) => write_manifest(p, m),
            (None, Some((store, rest))) => store.delete_all(&[payload::join_key(rest, payload::MANIFEST_NAME)]).map_err(anyhow::Error::from),
            (None, None) => std::fs::remove_file(p.root.join(payload::MANIFEST_NAME)).map_err(anyhow::Error::from),
        };
    }
}

/// Rank 0's claim of a dataset's root for the whole datagen (`claim.rs`), taken before its manifest is
/// touched: of two datagens begun together one is refused. A corpus's own datagen, on a host this one
/// cannot see, is known to be dead by the live check its manifest has passed (`check_not_live`), had
/// it come to write that manifest; `was` is the one read.
fn claim_root(p: &Plan<'_, '_>, token: &str, was: Option<&Manifest>) -> Result<Claim> {
    let at = match &p.object {
        Some((store, rest)) => At::Key(store.clone(), rest.trim_matches('/').to_string()),
        None => At::Dir(p.root.clone()),
    };
    let over = |o: &Value| was.is_some_and(|m| dead_by_manifest(m, o));
    let shown = at.show_root();
    let c = claim::take(at.clone(), CLAIM, claim::owner(token, "aeiou datagen"), json!({}), &over).with_context(|| format!("dataset `{}`: {shown}", p.name))?;
    // (one that began and ended since this one found the root empty)
    if was.is_none() && at.has(payload::MANIFEST_NAME)? {
        bail!("dataset `{}`: another datagen has just written {shown}", p.name);
    }
    Ok(c)
}

/// That every root is still this datagen's.
fn still_claimed(claims: &[Claim]) -> Result<()> {
    for c in claims {
        if !c.mine()? {
            bail!("{}: its claim {CLAIM} was taken over while this datagen was at work, and its manifest is the other's to write now: let that one end", c.at().show_root());
        }
    }
    Ok(())
}

/// Refuse to go on when the manifest at the root is no longer the one this datagen was given:
/// another took the corpus up while this one planned.
fn still_as_read(p: &Plan<'_, '_>, was: &Manifest) -> Result<()> {
    let now = match &p.object {
        Some((store, rest)) => Manifest::read_object(store, rest),
        None => Manifest::read(&p.root),
    }
    .with_context(|| format!("dataset `{}`", p.name))?;
    if (&now.state, &now.progress, now.id()) != (&was.state, &was.progress, was.id()) {
        bail!("dataset `{}`: another datagen has begun changing the corpus since this one read its manifest; let it end", p.name);
    }
    Ok(())
}

/// This rank's progress document: per dataset, its note (`Plan::note`), and its share of the state. `tcp`: another
/// rank's coordinator, which holds the runs granted it that no writer has taken.
fn progress_doc(plans: &[Plan<'_, '_>], state: &crate::state::Watch, tcp: Option<&Tcp>) -> Value {
    let n = |x: &AtomicU64| x.load(Ordering::Relaxed);
    json!({"state": {"files": n(&state.files), "done": n(&state.done), "bytes": n(&state.bytes)}, "datasets": plans.iter().map(|p| (p.name.to_string(), p.note(tcp))).collect::<serde_json::Map<_, _>>()})
}

/// Flush what this rank has written of the datasets: what `O_DIRECT` left to the page cache, and the
/// metadata. Their directories alone, each made before the gate: `--root`, or a place a name this
/// datagen writes nothing of was given, may not exist (a state's roots are flushed where they are
/// made, `state.rs`). `over`: every write is done, so this is the last. An error once a flush of
/// any of them has failed, this one or an earlier.
fn flush(plans: &[Plan<'_, '_>], over: bool) -> Result<()> {
    let mut first = None;
    for p in plans {
        let mut f = p.flushes.lock().unwrap();
        if let (Some(at), false, None) = (&f.at, f.over, &f.lost) {
            if let Err(e) = at.sync() {
                f.lost = Some(format!("dataset `{}`: the file system lost a write it had taken, and does not say which: every file this datagen wrote is unfinished, and is written again by `aeiou datagen --resume {}`: {e:#}", p.name, p.root.display()));
            }
        }
        f.over |= over;
        if first.is_none() {
            first = f.lost.clone();
        }
    }
    first.map_or(Ok(()), |e| Err(anyhow::anyhow!("{e}")))
}

/// A manifest's progress record (`schema/README.md` §6): what is not yet written and flushed,
/// the counts, when, the window, what a change carries (`from`, `settle`), the claim boundary
/// and mark, and, from a datagen that is exiting, `stopped`.
fn progress_json(p: &Plan<'_, '_>, unfinished: &[(i64, i64)], counts: (u64, u64), claimed: Option<i64>, mark: Option<i64>, opts: &DatagenOpts, stopped: bool) -> Value {
    let mut v = json!({"unfinished": ranges_json(unfinished), "files_written": counts.0, "bytes_written": counts.1, "updated": now_f64(), "progress_secs": opts.progress.as_secs_f64()});
    for (k, x) in &p.carry {
        v[k] = x.clone();
    }
    if let Some(c) = claimed {
        v["claimed"] = json!(c);
    }
    if let Some(m) = mark {
        v["claimed_to"] = json!(m);
    }
    if stopped {
        v["stopped"] = json!(now_f64());
    }
    v
}

/// The progress window: note what is finished, flush, and tell rank 0 (`DESIGN_REVIEW.md`
/// §3.70); rank 0 merges every rank's latest note with its queue (the runs not handed out,
/// and those handed to a rank after the last it had seen when it took its note), rewrites
/// each manifest once, and prints one line. A rank not heard from yet counts as having
/// written nothing.
struct Ticker<'p, 'm, 'a> {
    plans: &'p [Plan<'m, 'a>],
    state: &'a crate::state::Watch,
    manifests: &'p [Manifest],
    /// Rank 0's.
    claims: &'p [Claim],
    opts: &'p DatagenOpts,
    hosts: Option<&'p Hosts<'p>>,
    t0: Instant,
}

impl Ticker<'_, '_, '_> {
    /// `last`: this datagen is exiting (stopped, or failed), so the manifests say no datagen
    /// is writing the corpus (`progress.stopped`).
    fn tick(&self, log: &Mutex<&mut (dyn Write + Send)>, last: bool) -> Result<()> {
        let rank = self.opts.rank;
        let remote = self.hosts.filter(|_| rank != 0).map(|h| h.tcp);
        let mut mine = progress_doc(self.plans, self.state, remote);
        match flush(self.plans, false) {
            // the last note is sent all the same: that nothing written counts
            Err(_) if last => mine = progress_doc(self.plans, self.state, remote),
            r => r?,
        }
        let mut docs = BTreeMap::new();
        if let Some(h) = self.hosts {
            h.tcp.progress(&mine)?;
            match h.server {
                Some(server) => docs = server.progress(),
                None => return Ok(()),
            }
        }
        docs.insert(rank, mine);
        still_claimed(self.claims)?;
        let ranks = self.opts.ranks.max(1);
        // the ids left (the rate's unit), and the files done and in all (the line's)
        let (mut done, mut total, mut left, mut bytes) = (0i64, 0i64, 0i64, 0u64);
        // an array file being written: its bytes so far and the part of it done, which the
        // line shows and the manifest does not count until the file is whole
        let (mut live_bytes, mut part) = (0u64, 0f64);
        for (p, base) in self.plans.iter().zip(self.manifests) {
            let mut unfinished = Vec::new();
            let (mut files, mut b, mut found_b) = (0u64, 0u64, 0u64);
            let doc = |r: i64| docs.get(&r).map(|d| &d["datasets"][p.name]);
            for r in 0..ranks {
                match doc(r) {
                    Some(d) => {
                        unfinished.extend(ranges_of(&d["unfinished"]));
                        files += d["files"].as_u64().unwrap_or(0);
                        b += d["bytes"].as_u64().unwrap_or(0);
                        found_b += d["found_bytes"].as_u64().unwrap_or(0);
                        live_bytes += d["live"]["bytes"].as_u64().unwrap_or(0);
                        part += d["live"]["part"].as_f64().unwrap_or(0.0);
                    }
                    None if p.queue.is_none() => unfinished.extend(share_of(p, r)),
                    None => {}
                }
            }
            let mut claimed = None;
            if let Some(q) = &p.queue {
                let q = q.lock().unwrap();
                unfinished.extend_from_slice(&q.runs[q.next..]);
                for r in 0..ranks {
                    let seen = doc(r).and_then(|d| d["seen"].as_u64()).unwrap_or(0) as usize;
                    let g = &q.grants[r as usize];
                    unfinished.extend_from_slice(&g[seen.min(g.len())..]);
                }
                claimed = p.claimed(&q);
            }
            let unfinished = merge_ranges(unfinished);
            let (files, b) = (files + p.before.0, b + p.before.1);
            // a shrink's ids reach past its count
            let ids = match p.meta {
                DsMeta::Files { .. } => p.meta.files().max(p.work.last().map_or(0, |r| r.1)),
                DsMeta::Array { .. } => 1,
            };
            let ids_left = unfinished.iter().map(|(a, b)| b - a).sum::<i64>();
            left += ids_left;
            // a chunked dataset's files are its chunks, written and found, as its summary counts them
            let (d, t) = match p.objects {
                Some(n) => (files.min(n) as i64, n as i64),
                None => (ids - ids_left, ids),
            };
            (done, total) = (done + d, total + t);
            // the rate's bytes are this datagen's: not a resume's objects found in the store
            bytes += (b - p.before.1).saturating_sub(found_b);
            let mut book = p.book.lock().unwrap();
            let mut m = base.clone();
            m.progress = progress_json(p, &unfinished, (files, b), claimed, book.mark, self.opts, last);
            write_manifest(p, &m)?;
            book.last = Some(m);
        }
        let secs = self.t0.elapsed().as_secs_f64();
        // the state's files, of every host heard from (each says its share before the gate)
        let of_state = |k: &str| docs.values().map(|d| d["state"][k].as_i64().unwrap_or(0)).sum::<i64>();
        let (sd, st) = (of_state("done"), of_state("files"));
        (done, total, left) = (done + sd, total + st, left + st - sd);
        bytes += of_state("bytes") as u64;
        // the rate of this datagen alone: a resume starts with the work of the one before
        let now = (st + self.plans.iter().map(|p| p.work.iter().map(|(a, b)| b - a).sum::<i64>()).sum::<i64>() - left) as f64 + part;
        let rest = left as f64 - part;
        let eta = if now > 0.0 && rest > 0.0 { format!(", about {:.0} s left", secs * rest / now) } else { String::new() };
        let bytes = bytes + live_bytes;
        let mut l = log.lock().unwrap();
        writeln!(l, "progress {secs:.1} s: {done}/{total} files, {} written, {}/s{eta}", crate::dryrun::human_bytes(bytes), crate::dryrun::human_bytes((bytes as f64 / secs.max(1e-9)) as u64))?;
        l.flush()?;
        Ok(())
    }
}

/// The manifest `--settle` starts from (`DESIGN_REVIEW.md` §3.70): an unfinished corpus
/// brought to the count it reached, claiming nothing new. `meta` is its dataset at the count
/// the manifest names (the one asked for). The count is the end of the runs handed out (from
/// the top down in a shrink: its start), whole files, never past the asked count nor short of
/// the one a grow or shrink began from; what is left to do is what was handed out and is not
/// done, and the band between the boundary and the mark, where a datagen that died after its
/// last window may have written or removed (strays past the count are removed, ids below it
/// written again). The result is `settling` (`progress.settle`), finished as a resume is.
pub fn settle_manifest(m: &Manifest, meta: &DsMeta<'_>) -> Result<Manifest> {
    let p = &m.progress;
    if !p["settle"].is_null() {
        // a settle that did not finish: its count is decided
        return Ok(m.clone());
    }
    let DsMeta::Files { spf, .. } = meta else { bail!("an `array` dataset is one file: `--resume` finishes it") };
    let Some(claimed) = p["claimed"].as_i64() else { bail!("the manifest records no claim boundary (an earlier aeiou wrote it): `--resume` finishes it") };
    let mark = p["claimed_to"].as_i64().unwrap_or(claimed);
    let n = meta.count();
    let from = p["from"].as_i64();
    let desc = m.state == payload::STATE_SHRINKING;
    let s = if desc { n.max(from.unwrap_or(n).min(claimed * spf)) } else { from.unwrap_or(0).max(n.min(claimed * spf)) };
    if s == 0 {
        bail!("its manifest says that no file was handed out, so a settled corpus would be empty: `--resume` writes it whole, or remove the directory");
    }
    let near = |(a, b): (i64, i64)| if desc { (a.max(claimed), b) } else { (a, b.min(claimed)) };
    let mut t: Vec<(i64, i64)> = m.unfinished().into_iter().map(near).collect();
    t.push(if desc { (mark, claimed) } else { (claimed, mark) });
    let t = merge_ranges(t);
    let inside = |id: i64| t.iter().any(|(a, b)| (*a..*b).contains(&id));
    let target = meta.with_count(s);
    let (mut files, mut bytes) = (p["files_written"].as_u64().unwrap_or(0), p["bytes_written"].as_u64().unwrap_or(0));
    // ids the corpus keeps that no window counted: a shrink settled above its count keeps old
    // files from the new short last one up; a grow settled at its old count keeps the old
    // short last file
    let kept = match from {
        Some(_) if desc && s > n => (n / spf, target.files()),
        Some(f) if !desc && s == f => (f / spf, target.files()),
        _ => (0, 0),
    };
    for id in kept.0..kept.1 {
        if !inside(id) {
            files += objects_of(&target, id)?;
            bytes += target.file_size(id)? as u64;
        }
    }
    let mut r = m.clone();
    let Some(def) = r.dataset.as_object_mut().filter(|d| d["layout"] != "array") else { bail!("an `array` is one file: `--resume` finishes it") };
    def.insert("count".into(), json!(s));
    let mut progress = json!({"unfinished": ranges_json(&t), "files_written": files, "bytes_written": bytes, "settle": {"asked": n, "count": s}, "updated": p["updated"], "progress_secs": p["progress_secs"]});
    if let Some(f) = from {
        progress["from"] = json!(f);
    }
    r.progress = progress;
    Ok(r)
}

/// Above this share of a file system's free space, `check_space` warns.
pub const SPACE_WARN: f64 = 0.9;

/// The capacity check before a datagen writes anything (`DESIGN_REVIEW.md` §3.74 item 4):
/// the bytes still to write for each dataset (its projection, `project.rs`, less what a
/// resumed or resized manifest says is already there, none of one `kept`; rank 0's to check), and for each state root
/// of `state` (its name, directory, and bytes: `state::Planned::needs`), summed per file system of
/// the directory roots, against what `statvfs` reports free to an unprivileged writer there.
/// Refused above it unless `ignore`; a line of warning above `SPACE_WARN` of it, and for an
/// object root, which has no free space to ask. File-system metadata, and what a system under
/// test saves by deduplicating or compressing the payload, are not counted. Returns the
/// lines to print.
pub fn check_space(loaded: &crate::Loaded, model: &Model<'_>, opts: &DatagenOpts, kept: &[&str], state: &[(String, PathBuf, u64)], ignore: bool) -> Result<Vec<String>> {
    use crate::dryrun::human_bytes;
    let threads = std::thread::available_parallelism().map(|n| n.get()).unwrap_or(1);
    let mut lines = Vec::new();
    // by file system: the datasets and the states on it, the bytes to write, its free bytes
    let mut fs: Vec<(u64, [Vec<String>; 2], u64, u64)> = Vec::new();
    let mut add = |kind: usize, name: &str, root: &Path, need: u64| -> Result<()> {
        let (dev, free) = free_space(root)?;
        let i = fs.iter().position(|f| f.0 == dev).unwrap_or_else(|| {
            fs.push((dev, Default::default(), 0, free));
            fs.len() - 1
        });
        fs[i].1[kind].push(format!("`{name}`"));
        fs[i].2 += need;
        Ok(())
    };
    for meta in model.datasets.iter().filter(|m| opts.rank == 0 && !kept.contains(&m.name())) {
        let name = meta.name();
        if !opts.datasets.is_empty() && !opts.datasets.iter().any(|d| d == name) {
            continue;
        }
        let rel = payload::dataset_root(&loaded.ast, name)?;
        let p = crate::project::project(meta, threads)?;
        let have = match &opts.resume {
            None => 0,
            Some(m) if opts.resize.is_none() => m.progress["bytes_written"].as_u64().unwrap_or(0),
            Some(m) => m.provenance["bytes_written"].as_u64().unwrap_or(0),
        };
        let mut need = p.bytes.saturating_sub(have);
        if need == 0 {
            continue;
        }
        if let Some((store, rest)) = opts.endpoints.object(&rel) {
            lines.push(format!("space: dataset `{name}`: {} to write to {}; an object store reports no free space, not checked", human_bytes(need), store.show(&rest)));
            continue;
        }
        let root = opts.endpoints.path(&opts.root, &rel);
        // what a killed datagen wrote past its last note is written over in place; looked for only
        // where the answer hangs on it
        if let (Some(m), None) = (&opts.resume, &opts.resize) {
            if need > free_space(&root)?.1 {
                need = need.saturating_sub(written_unnoted(meta, m, &|n| opts.endpoints.path(&opts.root, n))?);
            }
        }
        add(0, name, &root, need)?;
    }
    for (name, dir, need) in state.iter().filter(|s| s.2 > 0) {
        add(1, name, dir, *need)?;
    }
    for (_, names, need, free) in &fs {
        let named = names.iter().zip(["dataset(s)", "state(s)"]).filter(|(n, _)| !n.is_empty()).map(|(n, kind)| format!("{kind} {}", n.join(", "))).collect::<Vec<_>>().join(" and ");
        let what = format!("{named}: {} to write, {} free", human_bytes(*need), human_bytes(*free));
        if need > free {
            if !ignore {
                bail!("space: {what}: the {} does not fit (--ignore-space writes anyway, for a system that stores less than it is sent)", if names[0].is_empty() { "state" } else { "corpus" });
            }
            lines.push(format!("space: IGNORED: {what}"));
        } else if *need as f64 > SPACE_WARN * *free as f64 {
            lines.push(format!("space: {what}: above {:.0}% of the free space", SPACE_WARN * 100.0));
        } else {
            lines.push(format!("space: {what}"));
        }
    }
    Ok(lines)
}

/// The bytes on disk of the files of `meta` that `m`, its unfinished manifest, does not count as
/// written: of the ids a datagen may have been given, those up to its mark (`progress.claimed_to`).
pub fn written_unnoted(meta: &DsMeta<'_>, m: &Manifest, path: &dyn Fn(&str) -> PathBuf) -> Result<u64> {
    use std::os::unix::fs::MetadataExt;
    let mark = m.progress["claimed_to"].as_i64();
    let mut n = 0;
    for (a, b) in m.unfinished() {
        let (a, b) = match (meta, mark, m.state == payload::STATE_SHRINKING) {
            (DsMeta::Array { .. }, ..) => (a, b),
            (_, None, _) => continue,
            (_, Some(k), true) => (a.max(k), b),
            (_, Some(k), false) => (a, b.min(k)),
        };
        for id in a..b {
            for name in names(meta, id)? {
                n += std::fs::symlink_metadata(path(&name)).map_or(0, |m| m.len().min(m.blocks() * 512));
            }
        }
    }
    Ok(n)
}

/// The device and the bytes `statvfs` reports available to an unprivileged writer at `path`,
/// or at its nearest existing ancestor (a dataset root datagen has yet to create).
pub(crate) fn free_space(path: &Path) -> Result<(u64, u64)> {
    use std::os::unix::fs::MetadataExt;
    let mut p = path;
    // one that cannot be asked about is not one that is not there
    while !p.try_exists().with_context(|| p.display().to_string())? {
        p = p.parent().ok_or_else(|| anyhow::anyhow!("{}: no existing directory above it", path.display()))?;
        // the parent of a bare relative name (`dg1`) is the empty path: the current directory
        if p.as_os_str().is_empty() {
            p = Path::new(".");
        }
    }
    let dev = std::fs::metadata(p).with_context(|| p.display().to_string())?.dev();
    let c = std::ffi::CString::new(p.as_os_str().as_encoded_bytes())?;
    let mut v: libc::statvfs = unsafe { std::mem::zeroed() };
    if unsafe { libc::statvfs(c.as_ptr(), &mut v) } != 0 {
        return Err(std::io::Error::last_os_error()).with_context(|| format!("statvfs {}", p.display()));
    }
    Ok((dev, v.f_bavail as u64 * v.f_frsize as u64))
}

pub fn datagen(loaded: &crate::Loaded, cfg: &Config, params: &Params, model: &Model<'_>, opts: &DatagenOpts, hosts: Option<&Hosts<'_>>, log: &mut (impl Write + Send)) -> Result<Vec<DatasetResult>> {
    let spec = PayloadSpec::new(opts.dedupe, opts.compress);
    let ranks = opts.ranks.max(1);
    let rank = opts.rank;
    if rank < 0 || rank >= ranks {
        bail!("rank {rank} of {ranks}");
    }
    if ranks > 1 && hosts.is_none() {
        bail!("{ranks} ranks and no coordinator");
    }
    let made = payload::achieved_compress(spec.compress);
    if made != spec.compress as f64 && rank == 0 {
        writeln!(log, "compress {}: each 4 KiB piece holds {} random bytes, so the ratio made is {}; the manifest records it as compress_achieved", spec.compress, payload::random_per_piece(spec.compress), format!("{made:.4}").trim_end_matches('0'))?;
    }
    let host = crate::run::hostname();
    let base = Base { params_json: payload::params_json(&loaded.doc, cfg, params)?, host: host.clone() };
    let resume = opts.resume.as_ref();
    // a grow or shrink, begun now or resumed: the count the corpus had
    let from = resume.and_then(|m| m.progress["from"].as_i64());
    // a settle, begun now or resumed: the count asked for and the count settled at
    let settle = resume.map(|m| m.progress["settle"].clone()).filter(|v| !v.is_null());
    let desc = resume.is_some_and(|m| m.state == payload::STATE_SHRINKING);
    if let Some(m) = resume {
        if m.payload != spec {
            bail!("the corpus was written with the payload {} and this aeiou writes {}: a resume would mix them", payload_line(&m.payload), payload_line(&spec));
        }
        if model.datasets.len() != 1 {
            bail!("a resume finishes one dataset, not {}", model.datasets.len());
        }
    }

    // what each dataset is and where it goes, and the refusals those alone decide (a format
    // writer other than the one that wrote a resumed corpus, an `array` in an object store),
    // before the space, which asks the file system: a datagen refused anyway is never told
    // to free space first
    let mut checked = Vec::new();
    let mut kept = Vec::new();
    for meta in model.datasets.iter() {
        let name = meta.name();
        if !opts.datasets.is_empty() && !opts.datasets.iter().any(|d| d == name) {
            continue;
        }
        let container = match loaded.ast.datasets.get(name) {
            Some(d) if d.format.is_some() => Some(container(name, &payload::resolved_dataset(&loaded.doc, name, cfg)?)?),
            _ => None,
        };
        let rel = payload::dataset_root(&loaded.ast, name)?;
        let root = opts.endpoints.path(&opts.root, &rel);
        let object = opts.endpoints.object(&rel);
        if let Some(m) = resume {
            let mine = container.as_ref().map(|c| &c.format);
            if mine != m.format.as_ref() {
                let show = |f: Option<&Value>| f.map(|f| f.to_string()).unwrap_or_else(|| "none".into());
                bail!("dataset `{name}`: the corpus's format is {} and this aeiou writes {}: a resume would mix them", show(m.format.as_ref()), show(mine));
            }
        }
        if object.is_some() && matches!(meta, DsMeta::Array { .. }) {
            bail!("dataset `{name}`: an `array` dataset is a sparse layout written at offsets and has no object form; place it in a directory");
        }
        // a geometry the format writer cannot frame (a Parquet page past 2 GiB, a page header
        // outside the layout's band): refused here, not at the file that shows it
        #[cfg(feature = "formats")]
        if let Some(c) = &container {
            let threads = std::thread::available_parallelism().map(|n| n.get()).unwrap_or(1);
            c.writer.check(meta, threads).with_context(|| format!("dataset `{name}`"))?;
        }
        // the state is remade as often as a run changes it: beside one, this dataset already whole
        // is kept, the id says it is the same
        if opts.state.is_some() {
            let there = match &object {
                Some((store, rest)) => Manifest::read_object(store, rest),
                None => Manifest::read(&root),
            };
            let mut mine = Manifest {
                manifest_version: payload::MANIFEST_VERSION,
                state: payload::STATE_COMPLETE.into(),
                dataset: payload::resolved_dataset(&loaded.doc, name, cfg)?,
                payload: spec.clone(),
                format: container.as_ref().map(|c| c.format.clone()),
                provenance: Value::Null,
                progress: Value::Null,
            };
            // a corpus of more, whose first ids `aeiou run --subset` reads, is as whole
            let (asked, held) = (meta.count(), there.as_ref().map_or(0, |m| m.dataset["count"].as_i64().unwrap_or(0)));
            let more = held > asked && mine.dataset["access"] != "indexed";
            if more {
                mine.dataset = crate::run::with_count(&mine.dataset, held);
            }
            if let Some(m) = there.ok().filter(|m| m.state == payload::STATE_COMPLETE && payload::same(&m.normative(), &mine.normative())) {
                let at = object.as_ref().map_or_else(|| root.display().to_string(), |(store, rest)| store.show(rest));
                let more = if more { format!(" (a corpus of {held}, {asked} asked for: `aeiou run --subset`)") } else { String::new() };
                writeln!(log, "dataset {name}: already there at {at}, id {}: kept{more}", m.id())?;
                kept.push(name);
                continue;
            }
        }
        checked.push((meta, name, container, root, object));
    }
    let halt = crate::object::stop_flag();
    // the state: its roots looked at, and this host's share of it planned, by every host together
    let place = crate::state::Place { root: &opts.root, endpoints: &opts.endpoints, writers: opts.writers, compress: opts.compress };
    let (talk, watch) = (Rounds::new(hosts), crate::state::Watch { halt: halt.clone(), ..Default::default() });
    let planned = match &opts.state {
        Some(st) => crate::state::plan(loaded, cfg, model, &place, ranks, rank, st.rotate, &talk, &watch, log)?,
        None => None,
    };
    let dirs: Vec<_> = checked.iter().filter(|c| c.4.is_none()).map(|c| (format!("dataset `{}`", c.1), c.3.clone())).collect();
    crate::state::one_place(&dirs, ranks, rank, &talk, &watch)?;
    // the space, on rank 0 (the roots are the shared storage under test), and on a host with a
    // state root of its own: a refusal reaches every rank as the empty-root checks below do
    for line in check_space(loaded, model, opts, &kept, planned.as_ref().map_or(&[], |p| &p.needs), opts.ignore_space)? {
        writeln!(log, "{line}")?;
    }
    // the plan: this rank's share of each; every rank checks the roots are empty before the
    // gate, so no rank sees another's files (rank 0's manifest, written before the gate,
    // aside); a resume, whose format writer was checked above, does not
    let mut plans = Vec::new();
    let mut array_index = 0usize;
    for (meta, name, container, root, object) in checked {
        let mut present = std::collections::HashSet::new();
        if let (Some((store, rest)), true) = (&object, resume.is_some() && opts.resize.is_none()) {
            present = store.keys_below(rest)?.into_iter().collect();
        } else if let (Some((store, rest)), true) = (&object, resume.is_none()) {
            // but for rank 0's claim and manifest, or a dead datagen's claim
            let busy = store.non_empty_except(rest, if rank == 0 { CLAIM } else { ".aeiou-" })?;
            if busy {
                let shown = store.show(rest);
                if rank == 0 {
                    check_unclaimed(&At::Key(store.clone(), rest.trim_matches('/').to_string()), &format!("dataset `{name}`: {shown}"))?;
                }
                unfinished_corpus(name, &shown, Manifest::read_object(store, rest).ok(), &payload::resolved_dataset(&loaded.doc, name, cfg)?)?;
                bail!("dataset `{name}`: {shown} is not empty; datasets are read-only, remove it first");
            }
        } else if resume.is_none() {
            // empty, or not made yet: a root that cannot be read is neither (RC4 review)
            let entries = match std::fs::read_dir(&root) {
                Err(e) if e.kind() == std::io::ErrorKind::NotFound => Ok(Vec::new()),
                r => r.and_then(|d| d.collect::<std::io::Result<Vec<_>>>()),
            };
            let mut entries = entries.with_context(|| format!("dataset `{name}`: reading its root {}", root.display()))?;
            // a claim is no entry: whose it is, is asked when this datagen takes its own
            entries.retain(|e| !e.file_name().to_string_lossy().starts_with(CLAIM));
            // rank 0's probe, there for an instant (`one_place`), or one a killed datagen left
            entries.retain(|e| !e.file_name().to_string_lossy().starts_with(crate::state::PROBE));
            if rank == 0 && !entries.is_empty() {
                check_unclaimed(&At::Dir(root.clone()), &format!("dataset `{name}`: {}", root.display()))?;
            }
            // what a datagen killed as it wrote its manifest left: removed below, once it is too
            // old to be another's in hand
            let ages: Vec<_> = entries.iter().filter_map(|e| Some((e.path(), payload::temporary_age(&e.path())?))).collect();
            if rank == 0 && ages.len() == entries.len() {
                if let Some((p, a)) = ages.iter().find(|(_, a)| *a < payload::MANIFEST_TMP_SECS) {
                    bail!("dataset `{name}`: {} was written {a:.0} s ago: another datagen may be writing its manifest there, or one was killed as it did; run this again once it is {:.0} s old, and it is removed", p.display(), payload::MANIFEST_TMP_SECS);
                }
            }
            let n = entries
                .iter()
                .filter(|_| ages.len() < entries.len())
                .filter(|e| rank == 0 || !e.file_name().to_string_lossy().starts_with(payload::MANIFEST_NAME))
                .count();
            if n > 0 {
                unfinished_corpus(name, &root.display().to_string(), Manifest::read(&root).ok(), &payload::resolved_dataset(&loaded.doc, name, cfg)?)?;
                bail!("dataset `{name}`: {} is not empty ({n} entries); datasets are read-only, remove it first", root.display());
            }
        }
        let count = meta.count();
        // the count whose names may be on storage past this one's
        let asked = settle.as_ref().and_then(|s| s["asked"].as_i64());
        let reach = [from, asked].into_iter().flatten().fold(count, i64::max);
        let (work, before) = match resume {
            Some(m) if opts.resize.is_none() => (merge_ranges(m.unfinished()), (m.progress["files_written"].as_u64().unwrap_or(0), m.progress["bytes_written"].as_u64().unwrap_or(0))),
            // a grow or shrink begun now: the ids from the first whose bytes change (the old last
            // file when it was short; a shrink's new one) to the larger count's last, and the
            // corpus keeps the rest
            Some(m) => {
                let (Some(c0), DsMeta::Files { spf, .. }) = (from, meta) else { bail!("dataset `{name}`: only a `files` dataset grows or shrinks") };
                let old = meta.with_count(c0);
                let w0 = c0.min(count) / spf;
                let (mut files, mut bytes) = (0u64, 0u64);
                for id in w0..old.files() {
                    files += objects_of(&old, id)?;
                    bytes += old.file_size(id)? as u64;
                }
                let kept = (m.provenance["files_written"].as_u64().unwrap_or(0).saturating_sub(files), m.provenance["bytes_written"].as_u64().unwrap_or(0).saturating_sub(bytes));
                let end = old.files().max(meta.files());
                (if w0 < end { vec![(w0, end)] } else { Vec::new() }, kept)
            }
            None => (vec![(0, if let DsMeta::Files { .. } = meta { meta.files() } else { 1 })], (0, 0)),
        };
        if let DsMeta::Files { spf, .. } = meta {
            if from.is_some() || reach > count {
                // a short last file in the bucket under one count is not another's: write it again,
                // whichever left it: the count before a change, this one, or, at a settle, the one
                // the change was going to (RC4)
                for c in [from, asked, Some(count)].into_iter().flatten() {
                    if c % spf != 0 {
                        for n in names(meta, c / spf)? {
                            if let Some((_, rest)) = opts.endpoints.object(&n) {
                                present.remove(&rest);
                            }
                        }
                    }
                }
            }
        }
        let remove = (reach > count).then(|| meta.with_count(reach));
        let (share, owner, queue) = match meta {
            DsMeta::Files { dirs, .. } => {
                // rank 0 holds the queue; the boundary starts at the work's start, or where a
                // resumed manifest left it
                let queue = (rank == 0).then(|| {
                    let slots = ranks as usize * opts.writers.max(1);
                    let claimed0 = match resume {
                        Some(m) if opts.resize.is_none() => m.progress["claimed"].as_i64(),
                        _ => Some(if desc { work.last().map(|r| r.1).unwrap_or(0) } else { work.first().map(|r| r.0).unwrap_or(0) }),
                    };
                    Mutex::new(Queue { runs: runs_of(&work, dirs, slots, desc), next: 0, grants: vec![Vec::new(); ranks as usize], claimed0, step: MARK_BANDS * slots })
                });
                (Share::Files, None, queue)
            }
            DsMeta::Array { .. } => {
                let owner = array_owner(array_index, ranks);
                array_index += 1;
                // a resume whose array file was finished has nothing to write
                (if owner == rank && !work.is_empty() { Share::Array } else { Share::Other { owner } }, Some(owner), None)
            }
        };
        let mark = match resume {
            Some(m) if opts.resize.is_none() => m.progress["claimed_to"].as_i64(),
            _ => None,
        };
        let mut carry = serde_json::Map::new();
        if let Some(f) = from {
            carry.insert("from".into(), json!(f));
        }
        if let Some(s) = &settle {
            carry.insert("settle".into(), s.clone());
        }
        let objects = match meta {
            DsMeta::Files { chunk: Some(_), .. } if rank == 0 && !desc => {
                Some(crate::project::project(meta, std::thread::available_parallelism().map(|n| n.get()).unwrap_or(1))?.files)
            }
            _ => None,
        };
        plans.push(Plan { meta, name, root, object, container, share, owner, present, work, desc, queue, book: Mutex::new(Book { last: None, mark }), before, from, carry, remove, objects, track: Track::default(), flushes: Default::default(), mode: Mode::sharing(&halt) });
    }
    for p in &plans {
        if let Some(w) = p.meta.cut_to_slot().filter(|_| rank == 0) {
            writeln!(log, "{w}")?;
        }
        let w = p.work.iter().map(|(a, b)| b - a).sum::<i64>();
        if let (Some(c0), true, DsMeta::Files { spf, .. }) = (p.from, opts.resize.is_some(), p.meta) {
            let n = p.meta.count();
            if p.desc {
                let again = if n % spf != 0 { format!(", and file {} written again", n / spf) } else { String::new() };
                writeln!(log, "dataset {}: count {c0} -> {n}: {w} id(s) from the top down, the names past the new count removed{again}", p.name)?;
            } else {
                writeln!(log, "dataset {}: count {c0} -> {n}: {w} file(s) to write", p.name)?;
            }
        }
        match &p.share {
            Share::Files => {
                let unfinished = if resume.is_some() && opts.resize.is_none() { "unfinished " } else { "" };
                let files = p.meta.files();
                let end = p.work.last().map_or(0, |r| r.1);
                let what = if end > files {
                    // a shrink's or settle's ids reach past the count: say which, and what
                    // becomes of them
                    let ids = p.work.iter().map(|(a, b)| if b - a == 1 { format!("{a}") } else { format!("from {a} to {}", b - 1) }).collect::<Vec<_>>().join(", ");
                    let kept = p.work.iter().map(|(a, b)| (*b).min(files) - (*a).min(files)).sum::<i64>();
                    let again = if kept > 0 { format!("{kept} written, ") } else { String::new() };
                    format!("the {unfinished}ids {ids} of {end} ({again}those from {files} up removed)")
                } else {
                    format!("{w} {unfinished}id(s) of {files}")
                };
                let order = if p.desc { ", from the top down" } else { "" };
                match p.queue.as_ref().map(|q| q.lock().unwrap().runs.len()) {
                    Some(n) if ranks > 1 => writeln!(log, "dataset {}: {what}, in {n} run(s) handed out by this rank in order{order}", p.name)?,
                    Some(n) => writeln!(log, "dataset {}: {what}, in {n} run(s){order}", p.name)?,
                    None => writeln!(log, "dataset {}: {what}, in runs claimed from rank 0", p.name)?,
                }
            }
            Share::Array => writeln!(log, "dataset {}: the array file, written by this rank", p.name)?,
            Share::Other { owner } => writeln!(log, "dataset {}: the array file, written by rank {owner}", p.name)?,
        }
        if rank == 0 && opts.dedupe > 1 && gaps(p.meta) {
            writeln!(log, "dataset {}: --dedupe {}: the ratio is below it: an array repeats 1 MiB blocks of its file, and the gaps its records leave in their slots fall at other places in each", p.name, opts.dedupe)?;
        }
    }
    log.flush()?;

    // the headers a container takes from its library: rank 0 makes them, Start carries them
    if rank == 0 {
        let share = make_headers(&mut plans, log)?;
        if let Some(m) = resume {
            // the library that made the corpus's headers must make the same ones now
            for p in &plans {
                let Some(c) = &p.container else { continue };
                // a grow, shrink, or settle changes the short last file's header alone: those both have must agree
                let (now, was) = (&c.headers["sha256"], &m.provenance["headers"]["sha256"]);
                let differ = match opts.begun() {
                    None => now != was,
                    Some(_) => now.as_object().into_iter().flatten().any(|(k, v)| was.get(k).is_some_and(|w| w != v)),
                };
                if !c.headers.is_null() && differ {
                    bail!("dataset `{}`: aeiou-header made headers other than the corpus's ({} against {}): a resume would mix them", p.name, c.headers["sha256"], m.provenance["headers"]["sha256"]);
                }
            }
        }
        if let Some(server) = hosts.and_then(|h| h.server) {
            server.share(share);
        }
    }
    // the roots, after every refusal the plan and the headers decide (a missing or failing
    // aeiou-header among them): a refused datagen leaves nothing behind
    let mut made: Vec<(&Path, PathBuf)> = Vec::new();
    for p in &plans {
        if p.object.is_none() {
            // the topmost directory this creates, so a root that cannot be made takes back the
            // ones made before it (each only while empty)
            let top = p.root.ancestors().take_while(|a| a.try_exists().is_ok_and(|e| !e)).last().map(Path::to_path_buf);
            if let Some(top) = top {
                made.push((&p.root, top));
            }
            match std::fs::create_dir_all(&p.root).with_context(|| format!("creating {}", p.root.display())).and_then(|_| Flush::open(&p.root)) {
                Ok(at) => p.flushes.lock().unwrap().at = Some(at),
                Err(e) => {
                    for (root, top) in made.iter().rev() {
                        unmake(root, top);
                    }
                    return Err(e);
                }
            }
        }
    }

    // the manifests from the start (DESIGN_REVIEW.md §3.70): `writing`, everything unfinished,
    // so a corpus never holds a file without saying what it is meant to be (no rank but 0 reads a
    // resume's: it came with `Welcome`). A resume's says from here on that a datagen is writing it,
    // no longer that one stopped: a second `--resume` or `--settle` is refused (RC4)
    let started = now_secs();
    let mut manifests = Vec::new();
    // what is put back when the start gate does not open
    let original = opts.begun().or(resume);
    let (mut claims, token): (Vec<Claim>, String) = (Vec::new(), format!("{:016x}", claim::random()));
    for (at, p) in plans.iter().enumerate() {
        if rank == 0 && p.object.is_none() {
            payload::remove_killed_manifests(&p.root);
        }
        let claimed = p.queue.as_ref().and_then(|q| p.claimed(&q.lock().unwrap()));
        let mark = p.book.lock().unwrap().mark;
        let m = match resume {
            Some(m) => {
                let mut m = m.clone();
                // the new count's manifest, before anything is removed or written
                m.progress = progress_json(p, &p.work, p.before, claimed, mark, opts, false);
                if opts.begun().is_some() {
                    if let Some(c) = p.container.as_ref().filter(|c| !c.headers.is_null()) {
                        m.provenance["headers"] = c.headers.clone();
                    }
                }
                if rank == 0 {
                    claims.push(claim_root(p, &token, original)?);
                    // one that changed meanwhile is another datagen's now, and left to it
                    let same = original.map_or(Ok(()), |was| still_as_read(p, was));
                    // a write that failed may have replaced it all the same (the directory's sync)
                    let mine = if same.is_ok() { at + 1 } else { at };
                    if let Err(e) = same.and_then(|_| write_manifest(p, &m)) {
                        take_back(&plans[..mine], original);
                        return Err(e);
                    }
                }
                m
            }
            None => {
                let mut m = base.manifest(loaded, cfg, &spec, p, ranks, started)?;
                m.progress = progress_json(p, &p.work, (0, 0), claimed, mark, opts, false);
                if rank == 0 {
                    // of two datagens that both found the root empty, one goes on (RC4)
                    let claimed = claim_root(p, &token, None).map(|c| claims.push(c));
                    let mine = if claimed.is_ok() { at + 1 } else { at };
                    if let Err(e) = claimed.and_then(|_| write_manifest(p, &m)) {
                        take_back(&plans[..mine], None);
                        return Err(e);
                    }
                }
                m
            }
        };
        p.book.lock().unwrap().last = Some(m.clone());
        manifests.push(m);
    }

    let planned = Mutex::new(planned);
    // the gate: no rank writes before every rank has checked; when it does not open, nothing
    // was written, and rank 0 takes back its manifests (never a resumed corpus's)
    if let Some(h) = hosts {
        let (_t0, names, shared) = match h.tcp.ready_shared() {
            Ok(x) => x,
            Err(e) => {
                if rank == 0 {
                    take_back(&plans, original);
                }
                return Err(e);
            }
        };
        // caught before the gate is said to have opened: a signal between the two ended this host
        // alone, by the signal's default (RC3)
        if opts.sigint {
            crate::run::catch_stop_signals();
        }
        writeln!(log, "start gate: {} host(s) ready ({})", names.len(), names.join(", "))?;
        log.flush()?;
        if rank != 0 {
            // rank 0's manifest, written before the gate, is there or this is another store (RC5)
            for p in &plans {
                if let Some((store, rest)) = &p.object {
                    if store.get(&crate::payload::join_key(rest, payload::MANIFEST_NAME))?.is_none() {
                        bail!("dataset `{}`: {} on rank {rank} ({host}) has no manifest of rank 0's: the hosts write one corpus together, so each needs the same bucket and server (AWS_ENDPOINT_URL, --endpoint)", p.name, store.show(rest));
                    }
                }
            }
            take_headers(&mut plans, &shared)?;
        }
    }

    // the writes, with a progress window beside them, a watch for Ctrl-C and for another host
    // stopping, and on rank 0 the answers to the other ranks' claims; then the metadata to
    // stable storage, a last note, and (several hosts) this rank's part to rank 0, whose
    // window runs until every part is in
    if opts.sigint {
        crate::run::catch_stop_signals();
    }
    let remote = hosts.filter(|_| rank != 0).map(|h| h.tcp);
    let ticker = Ticker { plans: &plans, state: &watch, manifests: &manifests, claims: &claims, opts, hosts, t0: Instant::now() };
    let log_m: Mutex<&mut (dyn Write + Send)> = Mutex::new(log);
    let (stop, stopped) = std::sync::mpsc::channel::<()>();
    let over = AtomicBool::new(false);
    let mut parts: BTreeMap<i64, Value> = BTreeMap::new();
    let mut verdict = None;
    let mut written = Vec::new();
    // a panic is this host's failure, with its message (RC4)
    let phase: Result<()> = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| std::thread::scope(|s| {
        // however this scope is left, a panic or a thread that cannot be started included, the
        // threads started below end, for which it waits
        let ends = Over(&over, &stop, &halt, false.into());
        let stops = halt.clone();
        let (ticker, log_m, halt, over, plans) = (&ticker, &log_m, &*halt, &over, &plans);
        thread_in(s, "the progress", move || {
            crate::object::stop_with(stops);
            while let Err(std::sync::mpsc::RecvTimeoutError::Timeout) = stopped.recv_timeout(opts.progress) {
                if let Err(e) = ticker.tick(log_m, false) {
                    // a write was lost: the writers stop, and the flush after them says why
                    if plans.iter().any(|p| p.flushes.lock().unwrap().lost.is_some()) {
                        halt.store(true, Ordering::Relaxed);
                        break;
                    }
                    let _ = writeln!(log_m.lock().unwrap(), "  progress: {e:#}");
                }
            }
        })?;
        // Ctrl-C here reaches every host through rank 0; a halt or a failure anywhere stops
        // this host's writers
        thread_in(s, "the watch for a stop", move || {
            let mut sent = false;
            while !over.load(Ordering::Relaxed) {
                if opts.sigint && !sent && crate::run::stop_signal().is_some() {
                    sent = true;
                    match hosts {
                        Some(h) => {
                            if h.tcp.halt().is_err() {
                                halt.store(true, Ordering::Relaxed);
                            }
                        }
                        None => halt.store(true, Ordering::Relaxed),
                    }
                }
                if hosts.is_some_and(|h| h.tcp.halted() || h.tcp.abort_reason().is_some()) {
                    halt.store(true, Ordering::Relaxed);
                }
                std::thread::sleep(Duration::from_millis(20));
            }
        })?;
        if let Some(server) = hosts.and_then(|h| h.server) {
            thread_in(s, "the other hosts' claims", move || {
                while !over.load(Ordering::Relaxed) {
                    let Some((r, ds, ticket)) = server.next_claim(Duration::from_millis(50)) else { continue };
                    let run = match plans.iter().find(|p| p.name == ds && p.queue.is_some()) {
                        Some(p) => p.take(r, halt.load(Ordering::Relaxed)),
                        None => Ok(None),
                    };
                    match run {
                        Ok(run) => server.grant(r, &ds, ticket, run),
                        Err(e) => {
                            server.stop(&format!("{e:#}"));
                            server.grant(r, &ds, ticket, None);
                        }
                    }
                }
            })?;
        }
        let r = (|| {
            for p in plans {
                let w = write_share(p, opts, &spec, &p.mode, remote);
                for n in p.mode.take_notes() {
                    writeln!(log_m.lock().unwrap(), "  {n}")?;
                }
                if p.remove.is_some() {
                    writeln!(log_m.lock().unwrap(), "dataset {}: {} name(s) removed on this rank", p.name, p.track.removed.load(Ordering::Relaxed))?;
                }
                written.push(w?);
            }
            flush(plans, true)?;
            // this host's share of the state at time zero, after its datasets (contract 0.38)
            // (every host, stopping or not: they meet in its rounds)
            let state = match planned.lock().unwrap().take() {
                Some(p) => {
                    let part = p.make(&place, &talk, &watch);
                    for n in watch.notes.lock().unwrap().drain(..) {
                        writeln!(log_m.lock().unwrap(), "  {n}")?;
                    }
                    part?
                }
                None => Value::Null,
            };
            let mine = json!({
                "host": host,
                "halted": halt.load(Ordering::Relaxed),
                "datasets": plans.iter().zip(&written).map(|(p, w)| (p.name.to_string(), part_json(rank, &host, w, &p.mode))).collect::<serde_json::Map<_, _>>(),
                "state": state,
            });
            match hosts {
                None => {
                    parts.insert(0, mine);
                }
                Some(h) => {
                    // the last note, so rank 0's manifests do not wait a window for this rank
                    h.tcp.progress(&progress_doc(plans, &watch, remote))?;
                    h.tcp.done(&mine)?;
                    match h.server {
                        Some(server) => parts = server.gathered().context("gathering every rank's part")?,
                        // rank 0's verdict, waited for here, while Ctrl-C on this host is still
                        // watched for: the others may write for long yet (RC3); the last note is sent
                        None => {
                            let _ = stop.send(());
                            verdict = Some(h.tcp.result());
                        }
                    }
                }
            }
            Ok(())
        })();
        ends.3.set(r.is_ok());
        r
    })))
    .unwrap_or_else(|p| Err(crate::run::panicked(p)));
    let mut sink = std::io::sink();
    let quiet: Mutex<&mut (dyn Write + Send)> = Mutex::new(&mut sink);
    // the dataset roots, as --resume and --settle take them, and the commands that go on
    let go_on = || {
        let roots: Vec<String> = plans.iter().map(|p| match &p.object {
            Some((store, rest)) => store.show(rest),
            None => p.root.display().to_string(),
        }).collect();
        let at = if roots.len() == 1 { roots[0].clone() } else { "ROOT".to_string() };
        let mut msg = String::new();
        if !roots.is_empty() {
            // (as the manifests stand, the last note of this one included where it was written)
            let settles = plans.iter().all(|p| p.book.lock().unwrap().last.as_ref().is_some_and(|m| goes_on(m, &at).1));
            let settle = if settles { format!(", `--settle {at}` keeps what it reached") } else { String::new() };
            msg += &format!("; the manifest records what is finished: `aeiou datagen --resume {at}` finishes the corpus{settle}");
        }
        if roots.len() > 1 {
            msg += &format!(" (ROOT each of {})", roots.join(", "));
        }
        if opts.state.is_some() {
            msg += "; the state is not finished: the same `aeiou datagen` again makes it";
            if !roots.is_empty() {
                msg += ", once the corpus is complete";
            }
        }
        msg
    };
    if let Err(e) = phase {
        // what is finished, recorded before the error is reported
        // (tried twice: it is what tells a resume that no datagen is writing, and the storage has
        // just failed one)
        let noted = if rank == 0 || hosts.is_some() { ticker.tick(&quiet, true).or_else(|_| ticker.tick(&quiet, true)) } else { Ok(()) };
        if rank != 0 {
            return Err(e);
        }
        // once the cause is mended, a failed datagen goes on as a stopped one does; a manifest that
        // could not be written now lists too much as unfinished, never too little
        let room = if opts.state.is_some() && [libc::ENOSPC, libc::EDQUOT].iter().any(|n| format!("{e:#}").contains(&format!("(os error {n})"))) { " (its first write needs room there too: make some, or remove the state's directory)" } else { "" };
        return Err(match noted {
            Ok(()) => anyhow::anyhow!("{e:#}{}{room}", go_on()),
            Err(w) => anyhow::anyhow!("{e:#}{}; that manifest could not be written this last time ({w:#}), so it lists files that are done as unfinished: `--resume` writes them again, once two progress windows have passed since it was written. Each command writes the manifest before anything else: mend what refused it first (on a full file system, make room)", go_on()),
        });
    }
    let log = log_m.into_inner().unwrap();
    if stopped_short(&parts) {
        halt.store(true, Ordering::Relaxed);
    }
    let halted = match (&verdict, hosts) {
        // a host other than rank 0: the datagen ended as rank 0 says, whatever this host's watch
        // saw, and one stopped by Ctrl-C on any host is stopped here too (RC3)
        (Some(Ok((ok, ..))), Some(h)) => !ok && h.tcp.halted(),
        // rank 0: a part that says it stopped is `stopped_short` above, and one never sent counts too
        _ => halt.load(Ordering::Relaxed) || (rank == 0 && hosts.is_some() && (parts.len() as i64) < ranks),
    };
    if let Some(reason) = hosts.and_then(|h| h.tcp.abort_reason()).filter(|_| halted) {
        // stopped because another host failed (or the coordinator went away): a failure, so
        // its reason and exit 1, not a Ctrl-C's 130; rank 0's own gathering fails the same way
        return Err(anyhow::anyhow!("{reason}"));
    }
    if halted {
        // stopped: every rank has noted what it finished; rank 0 records it once more
        let mut msg = "stopped".to_string();
        if rank == 0 {
            ticker.tick(&quiet, true)?;
            msg = if ranks > 1 { format!("all {ranks} ranks stopped") } else { "stopped".into() };
            msg += &go_on();
            if let Some(server) = hosts.and_then(|h| h.server) {
                server.finish(false, 0, Some("stopped".into()));
            }
        }
        writeln!(log, "{msg}")?;
        log.flush()?;
        return Err(Stopped(msg).into());
    }
    let wrote_manifest = rank == 0;
    if let Some(verdict) = verdict {
        let (ok, _, error) = verdict?;
        if !ok {
            bail!("{}", error.unwrap_or_else(|| "rank 0 failed".into()));
        }
    }

    // the last progress line, whatever the window (a datagen shorter than one printed none):
    // rank 0's, every rank's part in, every file done
    if wrote_manifest {
        let secs = ticker.t0.elapsed().as_secs_f64();
        let mut total = 0i64;
        let mut bytes = 0u64;
        for p in plans.iter() {
            total += match p.objects {
                Some(n) => n as i64,
                // a shrink's ids reach past its count, as `tick` counts them
                None => match p.meta {
                    DsMeta::Files { .. } => p.meta.files().max(p.work.last().map_or(0, |r| r.1)),
                    DsMeta::Array { .. } => 1,
                },
            };
            bytes += parts.values().map(|d| d["datasets"][p.name]["bytes_written"].as_u64().unwrap_or(0)).sum::<u64>();
        }
        for r in parts.values().flat_map(|d| d["state"]["roots"].as_array().into_iter().flatten()) {
            total += r["files"].as_i64().unwrap_or(0);
            bytes += r["done"]["bytes_written"].as_u64().unwrap_or(0);
        }
        writeln!(log, "progress {secs:.1} s: {total}/{total} files, {} written, {}/s, done", crate::dryrun::human_bytes(bytes), crate::dryrun::human_bytes((bytes as f64 / secs.max(1e-9)) as u64))?;
    }

    // the manifests, `complete`: rank 0's, once every rank's part is in
    let mut results = Vec::new();
    let mut done = 0;
    let mut manifest_error = None;
    // each dataset's files and bytes, once every rank's part is in
    let mut whole = Vec::new();
    for ((p, w), base_m) in plans.iter().zip(&written).zip(&manifests) {
        let (mut total_files, mut total_bytes, mut started, mut finished) = (0u64, 0u64, u64::MAX, 0u64);
        let (mut found_files, mut found_bytes) = (0u64, 0u64);
        let mut host_parts = Vec::new();
        let mut direct = true;
        for (_, doc) in &parts {
            let d = &doc["datasets"][p.name];
            if d.is_null() {
                continue;
            }
            // this dataset's root on that host
            direct &= d["direct"].as_bool().unwrap_or(false);
            total_files += d["files_written"].as_u64().unwrap_or(0);
            total_bytes += d["bytes_written"].as_u64().unwrap_or(0);
            found_files += d["files_found"].as_u64().unwrap_or(0);
            found_bytes += d["bytes_found"].as_u64().unwrap_or(0);
            started = started.min(d["started"].as_u64().unwrap_or(u64::MAX));
            finished = finished.max(d["finished"].as_u64().unwrap_or(0));
            host_parts.push(d.clone());
        }
        if wrote_manifest && host_parts.len() as i64 != ranks {
            manifest_error = Some(format!("dataset `{}`: {} of {ranks} ranks reported", p.name, host_parts.len()));
            break;
        }
        let mut manifest = base_m.clone();
        manifest.state = payload::STATE_COMPLETE.into();
        manifest.progress = Value::Null;
        let prov = &mut manifest.provenance;
        let started = if started == u64::MAX { w.started } else { started };
        let finished = finished.max(w.finished);
        if let Some(st) = &settle {
            // the corpus kept at the count it reached: the settle's record, and the change it
            // ended marked settled
            let mut this = json!({"state": base_m.state, "asked": st["asked"], "count": st["count"], "started": started, "finished": finished, "ranks": ranks, "hosts": host_parts, "direct": direct, "files_written": total_files, "bytes_written": total_bytes});
            if found_files > 0 {
                this["files_found"] = json!(found_files);
                this["bytes_found"] = json!(found_bytes);
            }
            match prov["settles"].as_array_mut() {
                Some(a) => a.push(this),
                None => prov["settles"] = json!([this]),
            }
            if let Some(last) = prov["resizes"].as_array_mut().and_then(|a| a.last_mut()).filter(|l| l["finished"].is_null()) {
                last["settled"] = st["count"].clone();
                last["finished"] = json!(finished);
            }
            prov["finished"] = json!(finished);
            prov["files_written"] = json!(total_files + found_files + p.before.0);
            prov["bytes_written"] = json!(total_bytes + found_bytes + p.before.1);
        } else if opts.resize.is_some() {
            // the change begun completes its record; the totals are what the corpus holds
            if let Some(last) = prov["resizes"].as_array_mut().and_then(|a| a.last_mut()) {
                for (k, v) in [("finished", json!(finished)), ("ranks", json!(ranks)), ("hosts", json!(host_parts)), ("direct", json!(direct)), ("files_written", json!(total_files)), ("bytes_written", json!(total_bytes))] {
                    last[k] = v;
                }
            }
            prov["finished"] = json!(finished);
            prov["files_written"] = json!(total_files + p.before.0);
            prov["bytes_written"] = json!(total_bytes + p.before.1);
        } else if resume.is_some() {
            // the datagen resumed keeps its record; each resume adds its own, what it wrote,
            // and the totals count every file written and flushed once (what the last window
            // recorded, then this datagen's, then the objects it found already in the store)
            let mut this = json!({"started": started, "finished": finished, "ranks": ranks, "hosts": host_parts, "direct": direct, "files_written": total_files, "bytes_written": total_bytes});
            if found_files > 0 {
                this["files_found"] = json!(found_files);
                this["bytes_found"] = json!(found_bytes);
            }
            match prov["resumes"].as_array_mut() {
                Some(a) => a.push(this),
                None => prov["resumes"] = json!([this]),
            }
            prov["finished"] = json!(finished);
            prov["files_written"] = json!(total_files + found_files + p.before.0);
            prov["bytes_written"] = json!(total_bytes + found_bytes + p.before.1);
        } else {
            prov["host"] = json!(parts.get(&0).and_then(|d| d["host"].as_str()).unwrap_or(&host));
            prov["hosts"] = json!(host_parts);
            prov["direct"] = json!(direct);
            prov["started"] = json!(started);
            prov["finished"] = json!(finished);
            prov["files_written"] = json!(total_files);
            prov["bytes_written"] = json!(total_bytes);
        }
        if wrote_manifest {
            whole.push((total_files + found_files + p.before.0, total_bytes + found_bytes + p.before.1));
            let count = manifest.dataset["count"].as_i64().unwrap_or_else(|| p.meta.count());
            if let Err(e) = write_inventory(p, count, opts, &spec, &p.mode) {
                manifest_error = Some(format!("{e:#}"));
                break;
            }
            if let Err(e) = still_claimed(&claims).and_then(|_| write_manifest(p, &manifest)) {
                manifest_error = Some(format!("{e:#}"));
                break;
            }
        }
        done += 1;
        results.push(DatasetResult {
            name: p.name.to_string(),
            root: match &p.object {
                Some((store, rest)) => PathBuf::from(store.show(rest)),
                None => p.root.clone(),
            },
            files: w.files,
            bytes: w.bytes,
            total_files: if wrote_manifest { total_files } else { w.files },
            total_bytes: if wrote_manifest { total_bytes } else { w.bytes },
            found: w.found.0,
            total_found: if wrote_manifest { found_files } else { w.found.0 },
            id: manifest.id(),
            elapsed: w.elapsed,
            wrote_manifest,
            owner: match p.share {
                Share::Other { owner } => Some(owner),
                _ => None,
            },
            format: p.container.as_ref().map(|c| format!("{}, {}", c.format["class"].as_str().unwrap_or("?"), c.format["writer"].as_str().unwrap_or("?"))),
        });
    }
    // a manifest or an inventory that could not be written: the corpus is whole but for it, and no
    // datagen is writing it, so a resume need not wait to finish it
    if let Some((counts, p)) = whole.get(done).zip(plans.get(done)).filter(|_| still_claimed(&claims).is_ok()) {
        let claimed = p.queue.as_ref().and_then(|q| p.claimed(&q.lock().unwrap()));
        let mut m = manifests[done].clone();
        m.progress = progress_json(p, &[], *counts, claimed, p.book.lock().unwrap().mark, opts, true);
        let _ = write_manifest(p, &m);
    }
    // the state's manifests, of the roots rank 0 shares with the others and of its own, before the
    // verdict: a failure here is every rank's
    if let (Some(st), true, None) = (&opts.state, wrote_manifest, &manifest_error) {
        let parts: BTreeMap<i64, Value> = parts.iter().map(|(r, p)| (*r, p["state"].clone())).collect();
        match crate::state::finish(loaded, cfg, &place, ranks, st.rotate, &parts, &watch) {
            Ok(lines) => *st.out.lock().unwrap() = lines,
            Err(e) => manifest_error = Some(format!("{e:#}")),
        }
    } else if let Some(st) = opts.state.as_ref().filter(|_| !wrote_manifest) {
        st.out.lock().unwrap().push("state: this host's share made; rank 0 writes the manifests of the roots it shares".into());
    }
    if let Some(h) = hosts {
        if let Some(server) = h.server {
            // the verdict: every rank exits with it
            server.finish(manifest_error.is_none(), 0, manifest_error.clone());
        }
    }
    if let Some(e) = manifest_error {
        bail!("{e}");
    }
    let _ = log;
    Ok(results)
}

/// Whether a host's part says it stopped, so may lack files: never a complete manifest, though
/// rank 0's own watcher has not seen the stop yet.
fn stopped_short(parts: &BTreeMap<i64, Value>) -> bool {
    parts.values().any(|p| p["halted"] == true)
}

#[cfg(test)]
mod tests {
    #[test]
    fn a_part_that_says_it_stopped_ends_no_manifest() {
        let parts = |halted: [bool; 2]| (0..).zip(halted).map(|(r, h)| (r, json!({"halted": h}))).collect();
        assert!(!stopped_short(&parts([false, false])));
        assert!(stopped_short(&parts([false, true])) && stopped_short(&parts([true, false])));
    }

    use super::*;

    /// A stop is not a failure, and the writers leave the file in hand at once when it comes:
    /// a range, and an `array` dataset's slots, write nothing more.
    #[test]
    fn a_stopped_datagen_writes_nothing_more_and_says_it_stopped() {
        assert_eq!(Halted.to_string(), "stopped");
        assert!(Mode::default().direct() && !Mode::default().halted());
        let buf = Aligned::new();
        assert!(buf.len() == BLOCK as usize && buf.iter().all(|b| *b == 0));
        let path = std::env::temp_dir().join(format!("aeiou-datagen-stopped-{}", std::process::id()));
        let _gone = crate::testing::Gone::at(&path);
        let f = File::create(&path).unwrap();
        let mode = Mode::sharing(&Arc::new(AtomicBool::new(true)));
        let (mut filler, mut buf) = (Filler::new(1), Aligned::new());
        let e = write_range(&f, false, &mode, &|_| 1, 0, 0, 100, &mut filler, &mut buf, &path).unwrap_err();
        assert!(e.is::<Halted>(), "{e:#}");
        let meta = DsMeta::Array { name: "a", file: "a.bin".into(), count: 2, slot: 64, size: crate::eval::RDist::Uniform { lo: 64, hi: 64 }, seed: 1, rank_key: 0 };
        assert_eq!(write_slots(&f, false, &mode, &meta, 0, 2, &|_| 1, 0, 128, &mut filler, &mut buf, &path).unwrap(), 0);
        assert_eq!(write_slots(&f, false, &mode, &meta, 64, 0, &|_| 1, 0, 128, &mut filler, &mut buf, &path).unwrap(), 0);
        let e = write_slots(&f, false, &mode, &meta, 64, 2, &|_| 1, 0, 128, &mut filler, &mut buf, &path).unwrap_err();
        assert!(e.is::<Halted>(), "{e:#}");
        assert_eq!(std::fs::metadata(&path).unwrap().len(), 0);
        std::fs::remove_file(&path).unwrap();
    }

    /// The live check against a manifest noted `ago` seconds back (negative: ahead of this
    /// clock) by a datagen with 30 s windows, or by one that stopped.
    #[test]
    fn a_manifest_younger_than_two_windows_is_live() {
        let check = |ago: f64, stopped: bool| {
            let payload = crate::payload::PayloadSpec::new(1, 1);
            let mut m = Manifest { manifest_version: 1, state: "writing".into(), dataset: json!({}), payload, format: None, provenance: Value::Null, progress: json!({"updated": now_f64() - ago, "progress_secs": 30.0}) };
            if stopped {
                m.progress["stopped"] = json!(now_f64());
            }
            check_not_live(&m, "--settle X").map_err(|e| e.to_string())
        };
        let e = check(5.0, false).unwrap_err();
        assert!(e.starts_with("--settle X: the manifest was updated 5") && e.contains(" s ago and its datagen notes progress every 30 s, so it may still be writing; stop it, or wait until 60 s have passed"), "{e}");
        assert!(check(40.0, false).is_err());
        let e = check(-2.5, false).unwrap_err();
        assert!(e.contains("the manifest was updated 2.5 s ahead of this host's clock and its datagen"), "{e}");
        check(90.0, false).unwrap();
        check(0.0, true).unwrap();
        check(-2.5, true).unwrap();
    }

    #[test]
    fn ranges_merge_in_order() {
        assert_eq!(merge_ranges(vec![(5, 9), (0, 2), (2, 3), (8, 12), (4, 4)]), vec![(0, 3), (5, 12)]);
        assert_eq!(merge_ranges(vec![]), vec![]);
    }
}
