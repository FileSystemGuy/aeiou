//! Brief item 59's state (contract 0.38, rule V42; `DESIGN_REVIEW.md` §3.100, "Stage 5's
//! points"): a namespace declared `state` is made before the run by `aeiou datagen` and changed
//! in place by the run. What it holds at time zero is what the abstract's ops planned before zero
//! (a timeline window's history, contract 0.37) leave in it, as a run of the whole history on
//! ideal storage would have left it: each file at its size, its content (the namespace seed's
//! alone, as a run writes it), and its mtime and atime, the fill's start plus its planned time;
//! each directory's mtime the same way.
//!
//! **The table.** A host walks the plan of the actor instances it runs (`run::gpu_range`, the
//! run's own split) and applies each history op to a table of the files alive at zero (a create
//! adds one, an unlink removes it), path, size, last write, and last read: a per-file structure,
//! the decided exception to "never materialize per-file data structures", bounded by the files
//! alive at zero and divided among the hosts. The run's startup walk keeps no such table.
//!
//! **What datagen does to a root,** one rule for a fill, a reset, and a difference: the target
//! is this plan's table T; what the root holds is believed to be C, the table of the plan its
//! manifest names (empty for an empty root), except the paths R the run named that left it dirty
//! (from its order log; without it, every path the ideal plan names, with a warning). A path in
//! R is made T's (written, or unlinked); any other is written when T has it and C has it
//! otherwise, unlinked when C has it and T does not, and only given T's times when both have it
//! at one size and seed, and C was made at T's `--compress` (a file's bytes are made of the three). On a root several hosts share, "T" in "unlinked" is every host's table and R
//! every host's run (`agree`). No tree walk, ever (§3.94 item 2).
//!
//! **The manifest** `.aeiou-state.json` at each root records the plan's identity (the
//! abstract's hash, the resolved parameters, the seed, the replicas, the content's compression),
//! the fill (its id, start, and end), the hosts, and the files; **the dirty marker**
//! `.aeiou-state.dirty`, written by `aeiou run` before its first op, records the run's directory.
//!
//! **The order datagen touches storage in** (RC2 review, 2026-12-29), so that a host may be killed
//! at any point and the root still says what it may hold. With several hosts, `|` is a round of
//! the coordinator every host waits in (`Talk`); a private root's steps are its own host's.
//!
//! 1. *Look and plan* (`plan`), before the start gate and before any dataset is written: every root
//!    is inspected, the hosts agree `|` which they share, the tables are walked, and `|` the space is
//!    checked; every refusal a host can make comes here, with nothing changed.
//! 2. *Begin.* The manifest, flushed to stable storage, becomes `writing`: `plan`, the plan it is
//!    going to, and `held`, the states whose files may be there already (the one it was complete
//!    for first, then each an unfinished datagen was going to), each its plan and the hosts' split. Rank 0 writes a shared root's. `|`
//! 3. *Unlink* what the target lacks: on a shared root only what no host's table holds, the hosts
//!    having told each other what they would remove. `|` Then the directories left empty. `|`
//! 4. *Write* what is missing or dirty, oldest first, each file's times right after it, then the
//!    directories and their times; and flush the file systems of the roots. `|`
//! 5. *Complete.* The manifest, flushed, becomes `complete`, and names in `reset` the marker this
//!    datagen dealt with; only then is the marker removed.
//!
//! Killed, or stopped, or failed:
//! - *in 1:* nothing changed; the next datagen and run do what they would have done.
//! - *in 2, before the rename:* as in 1.
//! - *from the rename in 2 to the one in 5, on any host:* `aeiou run` refuses the root (`its
//!   datagen did not finish`, or the marker, which stays). The next datagen, of any plan of the same
//!   abstract, believes no file of `plan` or of `held` (each is written, or unlinked), and when the
//!   marker is there also none the run named, in a walk of the plan of `held[0]`, which that run ran. A
//!   first fill has no `held`, and is finished the same way.
//! - *in 5, after the rename:* the root is complete. A marker equal to `reset` is void to both
//!   tools, so it does not matter whether its removal happened.
//!
//! From before step 1 looks at a root to the datagen's end, its host holds the root's claim
//! (`claim.rs`), rank 0 a shared one's, so no other datagen comes between any two of these steps
//! (2026-12-30, RC5: of two begun together both succeeded, and the manifest said `complete` over
//! files the other had removed). A claim whose datagen was killed is no hindrance on its own host.
//! With private roots one host may complete its own and another not: the run refuses the pair, since
//! their fills differ or one is unfinished, and the next datagen treats each by its own manifest.

use std::collections::{BTreeMap, HashMap, HashSet};
use std::io::Write;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};
use std::sync::Mutex;

use anyhow::{anyhow, bail, Context, Result};
use serde_json::{json, Value};

use crate::claim::{At, Claim, CLAIM};
use crate::eval::{build_model, Config, Model, Params};
use crate::vm::{actor_counts, Op, OpCtx, OpKind, Sink};

pub const MANIFEST: &str = ".aeiou-state.json";
pub const DIRTY: &str = ".aeiou-state.dirty";
/// 2 since 2026-12-29: instances that share names are merged by planned time (`Table::absorb`).
const FORMAT: u64 = 2;

/// The roots of the abstract's state namespaces, each once, sorted.
pub fn roots(ast: &crate::ast::Ast) -> Result<Vec<String>> {
    let mut out = Vec::new();
    for (name, n) in &ast.namespaces {
        if n.state == Some(true) {
            out.push(crate::payload::namespace_root(ast, name)?);
        }
    }
    out.sort();
    out.dedup();
    Ok(out)
}

/// The state root a relative path lies in: the longest that holds it.
pub(crate) fn root_of<'r>(roots: &'r [String], path: &str) -> Option<&'r str> {
    roots
        .iter()
        .filter(|r| r.is_empty() || path == r.as_str() || path.strip_prefix(r.as_str()).is_some_and(|rest| rest.starts_with('/')))
        .max_by_key(|r| r.len())
        .map(|r| r.as_str())
}

fn parent(path: &str) -> Option<&str> {
    path.rfind('/').map(|i| &path[..i])
}

/// A file alive at time zero: its size, the planned times (ns, negative) of its last write and
/// last read, and its content's seed (the namespace's; `payload::object_seed` keys it by path).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Ent {
    pub size: i64,
    pub mtime: i64,
    pub atime: i64,
    pub seed: u64,
    /// The planned time of the op that last made the name: an open with `O_CREAT`, or a rename.
    pub at: i64,
}

/// The files and directories of the state roots alive at time zero.
#[derive(Debug, Default, Clone)]
pub struct Table {
    pub files: HashMap<String, Ent>,
    /// A directory changed in the history (a file made or removed in it, or itself made): its
    /// planned mtime.
    pub dirs: HashMap<String, i64>,
    /// Kept where other instances may use the same names: the names (`gate::name_of`) the history
    /// removed, each at the planned time of its last removal.
    dead: Option<HashMap<u64, i64>>,
    /// The names an instance's own history leaves alive and another's removes later: not in the
    /// state, though that instance's run counts them made before it.
    gone: HashSet<u64>,
}

impl Table {
    /// Apply one op of the history, planned at `plan`, to the files of `roots`.
    pub fn apply(&mut self, op: &Op, plan: i64, roots: &[String]) {
        let inside = |p: &str| root_of(roots, p).is_some();
        let path = op.path;
        match op.kind {
            OpKind::Open if inside(path) => {
                let flags = crate::backend::open_flags(op.aux);
                if flags & libc::O_CREAT != 0 {
                    match self.files.get_mut(path) {
                        Some(e) => e.at = plan,
                        None => {
                            self.files.insert(path.to_string(), Ent { size: 0, mtime: plan, atime: plan, seed: op.seed, at: plan });
                            self.dir_changed(path, plan, roots);
                        }
                    }
                }
                if flags & libc::O_TRUNC != 0 {
                    if let Some(e) = self.files.get_mut(path) {
                        e.size = 0;
                        e.mtime = plan;
                    }
                }
            }
            // one of no bytes leaves the size and the times
            OpKind::Write if op.len > 0 && inside(path) => {
                if let Some(e) = self.files.get_mut(path) {
                    e.size = e.size.max(op.offset.saturating_add(op.len));
                    e.mtime = plan;
                    e.seed = op.seed;
                }
            }
            OpKind::Fallocate if inside(path) => {
                // every mode but the one that only reserves changes what the file holds
                if op.aux != crate::ast::FallocFlag::KEEP_SIZE.bit() {
                    if let Some(e) = self.files.get_mut(path) {
                        e.size = crate::vm::fallocated(e.size, op.offset, op.len, op.aux).unwrap_or(i64::MAX);
                        e.mtime = plan;
                    }
                }
            }
            OpKind::Read if inside(path) => {
                if let Some(e) = self.files.get_mut(path) {
                    e.atime = plan;
                }
            }
            OpKind::Truncate | OpKind::Ftruncate if inside(path) => {
                if let Some(e) = self.files.get_mut(path) {
                    e.size = op.len;
                    e.mtime = plan;
                }
            }
            OpKind::Unlink if inside(path) => {
                if self.files.remove(path).is_some() {
                    self.dir_changed(path, plan, roots);
                }
                self.removed(path, plan);
            }
            OpKind::Rename => {
                let to = op.path2.unwrap_or_default();
                let e = if inside(path) { self.files.remove(path) } else { None };
                if inside(path) {
                    self.dir_changed(path, plan, roots);
                    self.removed(path, plan);
                }
                if inside(to) {
                    if let Some(e) = e {
                        self.files.insert(to.to_string(), Ent { at: plan, ..e });
                    }
                    self.dir_changed(to, plan, roots);
                }
            }
            OpKind::Mkdir if inside(path) => {
                self.dirs.insert(path.to_string(), plan);
                self.dir_changed(path, plan, roots);
            }
            OpKind::Rmdir if inside(path) => {
                self.dirs.remove(path);
                self.dir_changed(path, plan, roots);
                self.removed(path, plan);
            }
            _ => {}
        }
    }

    fn removed(&mut self, path: &str, plan: i64) {
        if let Some(d) = &mut self.dead {
            d.insert(crate::gate::name_of(path), plan);
        }
    }

    /// Take in another instance's table: of a name both hold, the one made later (of two made at
    /// once, this one, the lower instance's).
    fn absorb(&mut self, o: Table) {
        for (p, e) in o.files {
            match self.files.get_mut(&p) {
                Some(x) if x.at >= e.at => {}
                Some(x) => *x = e,
                None => drop(self.files.insert(p, e)),
            }
        }
        for (d, t) in o.dirs {
            let x = self.dirs.entry(d).or_insert(t);
            *x = t.max(*x);
        }
        if let (Some(mine), Some(theirs)) = (&mut self.dead, o.dead) {
            for (n, t) in theirs {
                let x = mine.entry(n).or_insert(t);
                *x = t.max(*x);
            }
        }
    }

    /// Every instance absorbed: a name one of them removed after it was last made is not there.
    fn bury(&mut self) {
        let Some(dead) = &self.dead else { return };
        let gone = &mut self.gone;
        let mut alive = |p: &String, at: i64| {
            let n = crate::gate::name_of(p);
            let there = dead.get(&n).is_none_or(|t| *t <= at);
            if !there {
                gone.insert(n);
            }
            there
        };
        self.files.retain(|p, e| alive(p, e.at));
        self.dirs.retain(|p, t| alive(p, *t));
    }

    fn dir_changed(&mut self, child: &str, plan: i64, roots: &[String]) {
        if let Some(d) = parent(child) {
            if root_of(roots, d).is_some() || roots.iter().any(|r| r == d) {
                self.dirs.insert(d.to_string(), plan);
            }
        }
    }

    /// The files and bytes in `root`.
    pub fn count(&self, roots: &[String], root: &str) -> (u64, u64) {
        self.files.iter().filter(|(p, _)| root_of(roots, p) == Some(root)).fold((0, 0), |(n, b), (_, e)| (n + 1, b + e.size.max(0) as u64))
    }

    /// An order-independent sum over the files in `root`: path, size, and seed.
    pub fn fingerprint(&self, roots: &[String], root: &str) -> u64 {
        self.files
            .iter()
            .filter(|(p, _)| root_of(roots, p) == Some(root))
            .fold(0u64, |acc, (p, e)| acc.wrapping_add(xxhash_rust::xxh3::xxh3_64(format!("{p}\0{}\0{}", e.size, e.seed).as_bytes())))
    }
}

/// A walk's sink: the history into a table, and, when asked, the paths in the roots that the
/// ops from zero on name.
struct Walk<'t> {
    table: &'t mut Table,
    roots: &'t [String],
    named: Option<&'t mut HashSet<String>>,
}

impl<'m, 'a> Sink<'m, 'a> for Walk<'_> {
    fn op(&mut self, op: &Op, _ctx: &OpCtx) -> Result<()> {
        if let Some(n) = &mut self.named {
            for p in [Some(op.path), op.path2].into_iter().flatten() {
                if root_of(self.roots, p).is_some() {
                    n.insert(p.to_string());
                }
            }
        }
        Ok(())
    }

    fn history(&mut self, op: &Op, plan: i64) -> Result<()> {
        self.table.apply(op, plan, self.roots);
        Ok(())
    }
}

/// This host's instances, as the run splits them: (template, instance, count).
pub(crate) fn instances<'a>(model: &'a Model<'a>, ranks: i64, rank: i64, rotate: i64) -> Result<Vec<(&'a str, i64, i64)>> {
    let mut out = Vec::new();
    for (template, count) in actor_counts(model)? {
        let (lo, hi) = crate::run::gpu_range(count, ranks.max(1), rank, rotate);
        out.extend((lo..hi).map(|a| (template, a, count)));
    }
    Ok(out)
}

/// A host's place in a split of the instances: of how many ranks, which, and their rotation.
type Split = (i64, i64, i64);

/// The split whose instances' files a state (a manifest, or an entry of its `held`) left at a root
/// this host is to answer for: on a root the hosts share now, this host's own part of whatever is
/// there; on its own root, all that is there, the files of the rank the state was made as, which
/// need not be this one, or of every instance when one host or all of them made it.
fn split_of(state: &Value, shared: bool, mine: Split) -> Split {
    match state["shared"].as_bool() {
        _ if shared => mine,
        Some(false) => (state["ranks"].as_i64().unwrap_or(1), state["rank"].as_i64().unwrap_or(0), state["rank_rotate"].as_i64().unwrap_or(0)),
        _ => (1, 0, 0),
    }
}

/// The table this host's instances leave at time zero, and, with `named`, the paths in the roots
/// their ops from zero on name in the plan (ideal storage's walk). **The state at time zero** is
/// what the histories of all instances leave when merged by planned time (`DESIGN_REVIEW.md` §3.100,
/// 2026-12-29): of each name, the last op of any instance that made or removed it (of two at one
/// planned instant, the one that made it), each op doing what it does in its own instance's history. Instances on other hosts: `reconcile`.
pub fn canonical(model: &Model<'_>, roots: &[String], ranks: i64, rank: i64, rotate: i64, named: Option<&mut HashSet<String>>) -> Result<Table> {
    left_by(model, roots, (ranks, rank, rotate), named, shares_names(model)?)
}

/// `canonical`; with `several` false, every name any instance's own history leaves alive.
fn left_by(model: &Model<'_>, roots: &[String], (ranks, rank, rotate): Split, mut named: Option<&mut HashSet<String>>, several: bool) -> Result<Table> {
    let mut table = Table { dead: several.then(HashMap::new), ..Table::default() };
    for (template, actor, count) in instances(model, ranks, rank, rotate)? {
        let mut one = Table { dead: several.then(HashMap::new), ..Table::default() };
        crate::vm::run_actor(model, template, actor, count, Walk { table: &mut one, roots, named: named.as_deref_mut() })?;
        table.absorb(one);
    }
    table.bury();
    Ok(table)
}

/// Whether instances may use each other's names before time zero: there is a history, and more than
/// one instance.
fn shares_names(model: &Model<'_>) -> Result<bool> {
    Ok(crate::vm::window_history(model)? > 0 && actor_counts(model)?.iter().map(|(_, n)| n).sum::<i64>() > 1)
}

/// The log of a run ended (the run stopped early): the walk stops where it does.
const LOG_ENDED: &str = "the order log ended before the walk: the run stopped there";

/// Before the reason a log cannot be read on: the walk stops there too.
const LOG_CUT: &str = "the order log is cut: ";

/// The paths in the roots that a run named, from its order log in `order` (`order.rs`): the walk
/// of that run, as `dry-run --order` makes it, for this host's instances. A log that ends early
/// ends the walk there; a stopped run's names what the ops it lacks may have changed. With them,
/// why they may not be all of them: the first log that cannot be read to its end, or that ends
/// early and does not name those (a killed run's).
pub fn named_by_run(model: &Model<'_>, roots: &[String], ranks: i64, rank: i64, rotate: i64, order: &Path) -> Result<(HashSet<String>, Option<String>)> {
    let mut named = HashSet::new();
    let mut cut: Option<String> = None;
    let mut table = Table::default();
    for (template, actor, count) in instances(model, ranks, rank, rotate)? {
        let a = &model.ast.actors[template];
        let sink = Walk { table: &mut table, roots, named: Some(&mut named) };
        if !crate::ast::body_has_run_order(&a.body) {
            crate::vm::run_actor(model, template, actor, count, sink)?;
            continue;
        }
        let log = match crate::order::Reader::open(order, template, actor) {
            Ok(r) => std::sync::Arc::new(Mutex::new(r)),
            Err(e) => {
                cut.get_or_insert(format!("{e:#}"));
                continue;
            }
        };
        let mut vm = crate::vm::Vm::new(model, template, actor, count);
        let next = log.clone();
        vm.order_from_log(Box::new(move || {
            let r = next.lock().unwrap().next();
            r.map_err(|e| if e.to_string().contains("the log ends after") { anyhow!(LOG_ENDED) } else { anyhow!("{LOG_CUT}{e:#}") })
        }));
        vm.start(&a.body);
        let mut sink = sink;
        match crate::vm::drive(&mut vm, &mut sink) {
            Ok(()) => {}
            Err(e) if e.chain().any(|c| c.to_string() == LOG_ENDED) => {
                match log.lock().unwrap().stopped() {
                    Some(paths) => named.extend(paths.into_iter().filter(|p| root_of(roots, p).is_some())),
                    None => {
                        cut.get_or_insert(format!("the run was killed: {} ends with no word of what was in flight", crate::order::path(order, template, actor).display()));
                    }
                }
            }
            Err(e) if e.chain().any(|c| c.to_string().starts_with(LOG_CUT)) => {
                cut.get_or_insert(e.root_cause().to_string()[LOG_CUT.len()..].to_string());
            }
            Err(e) => return Err(e.context(format!("actor `{template}` instance {actor}"))),
        }
    }
    Ok((named, cut))
}

/// The plan's identity a state is made for: what decides its table.
/// The hosts are in it only for an abstract that reads `hosts` or `host_ranks` (contract 0.41),
/// whose plan alone they decide.
pub fn identity(loaded: &crate::Loaded, cfg: &Config, compress: u64) -> Result<Value> {
    let mut id = json!({
        "ast_sha256": loaded.sha256,
        "abstract": loaded.ast.name,
        "params": Value::Object(crate::payload::param_values(&loaded.doc, cfg)?.into_iter().collect()),
        "seed": cfg.seed,
        "replicas": cfg.replicas,
        "compress": compress,
    });
    if loaded.ast.uses_041.hosts {
        id["hosts"] = json!(cfg.hosts.max(1));
    }
    Ok(id)
}

/// This host: its name and `/etc/machine-id`.
pub fn host_record(rank: i64) -> Value {
    let id = std::fs::read_to_string("/etc/machine-id").map(|s| s.trim().to_string()).unwrap_or_default();
    json!({"rank": rank, "host": crate::run::hostname(), "machine_id": id})
}

/// A root's manifest and marker, as found.
#[derive(Debug)]
pub enum Found {
    /// No manifest and nothing but `.aeiou*` names (or no directory).
    Empty,
    /// Entries, and no manifest: what is there cannot be known.
    Unknown(usize),
    Manifest { m: Value, dirty: Option<Value> },
}

/// The states a manifest's root may hold files of, each with its `plan` and whose share of it the
/// root has (`HELD`): the one it is complete for; for an unfinished one, the state it was going to
/// and those it held.
fn states_of(m: &Value) -> Vec<&Value> {
    let mut v = vec![m];
    if m["status"] != "complete" {
        v.extend(m["held"].as_array().into_iter().flatten());
    }
    v
}

/// The state the run that marked a root started from: a run starts from a complete manifest alone, which is
/// the first an unfinished one held.
fn state_of_run(m: &Value) -> &Value {
    match m["held"].get(0) {
        Some(p) if m["status"] != "complete" => p,
        _ => m,
    }
}

/// What `held` keeps of a state's manifest: its plan, and which host's files these are.
const HELD: [&str; 6] = ["aeiou_state", "plan", "ranks", "rank_rotate", "rank", "shared"];

pub fn inspect(dir: &Path) -> Result<Found> {
    let mpath = dir.join(MANIFEST);
    let dirty = match std::fs::read_to_string(dir.join(DIRTY)) {
        Ok(t) => Some(serde_json::from_str::<Value>(&t).with_context(|| format!("{}", dir.join(DIRTY).display()))?),
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => None,
        Err(e) => return Err(e).with_context(|| format!("{}", dir.join(DIRTY).display())),
    };
    match std::fs::read_to_string(&mpath) {
        Ok(t) => {
            let m: Value = serde_json::from_str(&t).with_context(|| format!("{}", mpath.display()))?;
            // a marker the manifest says was dealt with, its datagen ended before removing it
            let dirty = dirty.filter(|d| *d != m["reset"]);
            Ok(Found::Manifest { m, dirty })
        }
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => {
            let n = match std::fs::read_dir(dir) {
                Ok(rd) => rd.filter(|e| e.as_ref().map_or(true, |e| !e.file_name().to_string_lossy().starts_with(".aeiou"))).count(),
                Err(e) if e.kind() == std::io::ErrorKind::NotFound => 0,
                Err(e) => return Err(e).with_context(|| format!("{}", dir.display())),
            };
            if n == 0 && dirty.is_none() {
                Ok(Found::Empty)
            } else {
                Ok(Found::Unknown(n))
            }
        }
        Err(e) => Err(e).with_context(|| format!("{}", mpath.display())),
    }
}

/// Written to a temporary name, flushed, and renamed into place, the directory flushed too.
fn write_json(path: &Path, v: &Value) -> Result<()> {
    crate::payload::replace_durably(&path.with_extension("tmp"), path, (serde_json::to_string_pretty(v)? + "\n").as_bytes())
}

fn unix_ns() -> i128 {
    std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).map_or(0, |d| d.as_nanos() as i128)
}

fn timespec(ns: i128) -> libc::timespec {
    libc::timespec { tv_sec: ns.div_euclid(1_000_000_000) as libc::time_t, tv_nsec: ns.rem_euclid(1_000_000_000) as libc::c_long }
}

/// Set `full`'s atime and mtime to `base` plus the planned times.
fn set_times(full: &Path, base: i128, atime: i64, mtime: i64) -> Result<()> {
    use std::os::unix::ffi::OsStrExt;
    let c = std::ffi::CString::new(full.as_os_str().as_bytes())?;
    let ts = [timespec(base + atime as i128), timespec(base + mtime as i128)];
    if unsafe { libc::utimensat(libc::AT_FDCWD, c.as_ptr(), ts.as_ptr(), 0) } != 0 {
        return Err(std::io::Error::last_os_error()).with_context(|| format!("setting the times of {}", full.display()));
    }
    Ok(())
}

/// What one root's work was.
#[derive(Debug, Default, Clone, PartialEq, Eq)]
pub struct Done {
    pub written: u64,
    pub bytes: u64,
    pub unlinked: u64,
    pub retimed: u64,
}

/// Where a state's roots are and how datagen writes them.
pub struct Place<'a> {
    pub root: &'a Path,
    pub endpoints: &'a crate::endpoint::Endpoints,
    pub writers: usize,
    pub compress: u64,
}

/// The hosts of a datagen talking while they make a state: every host calls `round` as many times,
/// in the same order, and each call gives every host every host's document, by rank, once all are in.
pub trait Talk {
    fn round(&self, mine: Value) -> Result<BTreeMap<i64, Value>>;
}

/// One host.
pub struct Alone;

impl Talk for Alone {
    fn round(&self, mine: Value) -> Result<BTreeMap<i64, Value>> {
        Ok(BTreeMap::from([(0, mine)]))
    }
}

/// What the datagen around a state's making shares with it.
#[derive(Default)]
pub struct Watch {
    /// The datagen is stopping (Ctrl-C, or another host failed).
    pub halt: std::sync::Arc<std::sync::atomic::AtomicBool>,
    /// This host's share: its files, those done, and the bytes written; for the progress line.
    pub files: AtomicU64,
    pub done: AtomicU64,
    pub bytes: AtomicU64,
    /// What the writers had to say (a file system without `O_DIRECT`).
    pub notes: Mutex<Vec<String>>,
    /// The roots this host holds, from `plan` to the datagen's end.
    pub(crate) held: Mutex<Probes>,
}

/// A round of `talk` among `ranks` hosts: every host's document, or `None` when any of them is
/// stopping (or gone, in a stopping datagen), which every host then learns of in the same round, so
/// they all leave here together.
fn round(talk: &dyn Talk, watch: &Watch, ranks: i64, mut mine: Value) -> Result<Option<BTreeMap<i64, Value>>> {
    mine["halted"] = json!(watch.halt.load(Ordering::Relaxed));
    let docs = talk.round(mine)?;
    if docs.len() as i64 != ranks.max(1) || docs.values().any(|d| d["halted"] == true) {
        watch.halt.store(true, Ordering::Relaxed);
        return Ok(None);
    }
    Ok(Some(docs))
}

/// Which of `roots` every host shares with rank 0, from each host's `saw` (its sight of rank 0's
/// probe, `docs` by rank): all of them, or none; a root some see is refused, on every host alike.
fn shared_roots(roots: &[String], docs: &BTreeMap<i64, Value>) -> Result<Vec<bool>> {
    let others: Vec<&Value> = docs.iter().filter(|(k, _)| **k != 0).map(|(_, d)| &d["saw"]).collect();
    roots
        .iter()
        .map(|r| match (others.iter().filter(|s| s[r.as_str()] == true).count(), others.len()) {
            (s, o) if s == o => Ok(o > 0),
            (0, _) => Ok(false),
            (s, o) => bail!("state root {r}/: {s} of the {o} other hosts see it and the rest do not: a root is shared by every host or by none"),
        })
        .collect()
}

/// How many names' hashes the hosts tell each other in one round, all together: 16 bytes each in
/// the message, so a round's stays about 16 MiB whatever the state's size.
const NAMES_A_ROUND: u64 = 1 << 20;

fn put_names(names: impl Iterator<Item = u64>) -> Value {
    use std::fmt::Write;
    let mut s = String::new();
    for n in names {
        let _ = write!(s, "{n:016x}");
    }
    json!(s)
}

/// Names in one order, so a manifest is the same however it was made.
fn put_sorted(names: &HashSet<u64>) -> Value {
    let mut v: Vec<u64> = names.iter().copied().collect();
    v.sort_unstable();
    put_names(v.into_iter())
}

fn take_names(v: &Value) -> Result<Vec<u64>> {
    let s = v.as_str().unwrap_or_default();
    s.as_bytes().chunks(16).map(|c| Ok(u64::from_str_radix(std::str::from_utf8(c)?, 16)?)).collect()
}

/// Finish `t`, this host's instances' table, on the roots the hosts share (`in_shared`), by the
/// other hosts' instances: a name another host's made later is that host's (of two made at once, the
/// lower rank's), one another host's removed later is not there. The hosts exchange the names their
/// tables hold and removed, by hash with the planned time, a part of the hash space at a time as
/// `agree` does; nothing, but for one short round, without a history that several instances share.
/// `None` when the datagen is stopping.
fn reconcile(talk: &dyn Talk, watch: &Watch, ranks: i64, rank: i64, in_shared: &dyn Fn(&str) -> bool, t: &mut Table, a_round: u64) -> Result<Option<()>> {
    let name = crate::gate::name_of;
    let dead = t.dead.take().unwrap_or_default();
    // (a removed name's root is not known by its hash: every one is told)
    let n = dead.len() + t.files.keys().chain(t.dirs.keys()).filter(|p| in_shared(p)).count();
    let Some(docs) = round(talk, watch, ranks, json!({"held": n}))? else { return Ok(None) };
    let total: u64 = docs.values().map(|d| d["held"].as_u64().unwrap_or(0)).sum();
    let parts = total.div_ceil(a_round / 2);
    let pairs = |v: Vec<u64>| v.chunks_exact(2).map(|c| (c[0], c[1] as i64)).collect::<Vec<_>>();
    for part in 0..parts {
        let here = |n: u64| n % parts == part;
        let alive = t.files.iter().map(|(p, e)| (p, e.at)).chain(t.dirs.iter().map(|(p, at)| (p, *at))).filter(|(p, _)| in_shared(p)).map(|(p, at)| (name(p), at));
        let told = json!({
            "alive": put_names(alive.filter(|(n, _)| here(*n)).flat_map(|(n, at)| [n, at as u64])),
            "dead": put_names(dead.iter().filter(|(n, _)| here(**n)).flat_map(|(n, at)| [*n, *at as u64])),
        });
        let Some(docs) = round(talk, watch, ranks, told)? else { return Ok(None) };
        // of each name: when it was last made and by the lowest rank that did then, last removed
        let (mut made, mut removed): (HashMap<u64, (i64, i64)>, HashMap<u64, i64>) = Default::default();
        for (r, d) in &docs {
            for (n, at) in pairs(take_names(&d["alive"])?) {
                let x = made.entry(n).or_insert((at, -r));
                *x = (at, -r).max(*x);
            }
            for (n, at) in pairs(take_names(&d["dead"])?) {
                let x = removed.entry(n).or_insert(at);
                *x = at.max(*x);
            }
        }
        let there = |n: u64| made.get(&n).is_some_and(|(at, _)| removed.get(&n).is_none_or(|t| t <= at));
        let gone = &mut t.gone;
        t.files.retain(|p, _| {
            let n = name(p);
            if !here(n) || !in_shared(p) {
                return true;
            }
            if !there(n) {
                gone.insert(n);
            }
            there(n) && made[&n].1 == -rank
        });
        t.dirs.retain(|p, _| {
            let n = name(p);
            let keep = !here(n) || !in_shared(p) || there(n);
            if !keep {
                gone.insert(n);
            }
            keep
        });
        // one of this host's instances lost the name to another of them, and a third's, on another
        // host, made it again
        t.gone.retain(|n| !here(*n) || !there(*n));
    }
    Ok(Some(()))
}

/// On the roots the hosts share (`in_shared`), agree on what goes: of `gone`, the paths this host
/// would unlink (its believed files and those its run named, less its own table), it keeps what
/// another host's table holds; and a path of its own table that another host's run named joins
/// `named`, so it is written, not believed. What the hosts exchange is the names each would
/// unlink, by hash (`gate::name_of`), a part of the hash space at a time (`NAMES_A_ROUND`), never a
/// table. A hash two names share (one pair in 2^64) keeps a file nothing reads or writes one again;
/// it never unlinks a file a host wants. `None` when the datagen is stopping.
fn agree(talk: &dyn Talk, watch: &Watch, ranks: i64, rank: i64, in_shared: &dyn Fn(&str) -> bool, want: &Table, named: &mut HashSet<String>, gone: &mut Vec<String>, a_round: u64) -> Result<Option<()>> {
    let name = crate::gate::name_of;
    let n = gone.iter().filter(|p| in_shared(p)).count();
    let Some(docs) = round(talk, watch, ranks, json!({"gone": n}))? else { return Ok(None) };
    let total: u64 = docs.values().map(|d| d["gone"].as_u64().unwrap_or(0)).sum();
    let parts = total.div_ceil(a_round);
    for part in 0..parts {
        let here = |p: &str| in_shared(p) && name(p) % parts == part;
        let of = |dirty: bool| put_names(gone.iter().filter(|p| here(p) && named.contains(*p) == dirty).map(|p| name(p)));
        let Some(docs) = round(talk, watch, ranks, json!({"named": of(true), "clean": of(false)}))? else { return Ok(None) };
        let (mut dirty, mut any) = (HashSet::new(), HashSet::new());
        for (_, d) in docs.iter().filter(|(r, _)| **r != rank) {
            dirty.extend(take_names(&d["named"])?);
            any.extend(take_names(&d["clean"])?);
        }
        let mut keep = Vec::new();
        for p in want.files.keys().filter(|p| here(p)) {
            let h = name(p);
            if dirty.contains(&h) {
                named.insert(p.clone());
                keep.push(h);
            } else if any.contains(&h) {
                keep.push(h);
            }
        }
        let Some(docs) = round(talk, watch, ranks, json!({"keep": put_names(keep.into_iter())}))? else { return Ok(None) };
        let mut kept = HashSet::new();
        for (_, d) in docs.iter().filter(|(r, _)| **r != rank) {
            kept.extend(take_names(&d["keep"])?);
        }
        gone.retain(|p| !(here(p) && kept.contains(&name(p))));
    }
    Ok(Some(()))
}

enum Act<'t> {
    Write(&'t str, &'t Ent),
    Times(&'t str, &'t Ent),
    Unlink(&'t str),
}

/// The changes to a host's share of the roots, in the module's order: `unlink`, `prune`, `write`.
struct Work<'a> {
    place: &'a Place<'a>,
    roots: &'a [String],
    base: i128,
    mode: crate::datagen::Mode,
    watch: &'a Watch,
    done: Mutex<BTreeMap<String, Done>>,
    /// The paths unlinked that turned out to be directories (a run's `mkdir`): `prune` removes them.
    made: Mutex<Vec<String>>,
}

impl<'a> Work<'a> {
    fn new(place: &'a Place<'a>, roots: &'a [String], base: i128, watch: &'a Watch) -> Work<'a> {
        let done = Mutex::new(roots.iter().map(|r| (r.clone(), Done::default())).collect());
        Work { place, roots, base, mode: crate::datagen::Mode::sharing(&watch.halt), watch, done, made: Default::default() }
    }

    /// Do `acts` in their order on the place's writers, or as many as were begun when the datagen
    /// stopped, a file in hand left there. `have`: what the roots are believed to hold.
    fn each(&self, acts: &[Act<'_>], have: &Table) -> Result<()> {
        let next = AtomicUsize::new(0);
        let err: Mutex<Option<anyhow::Error>> = Mutex::new(None);
        std::thread::scope(|s| {
            for _ in 0..self.place.writers.max(1) {
                let body = || {
                    let mut w = crate::datagen::WholeWriter::new(self.place.compress);
                    loop {
                        if self.mode.halted() || err.lock().unwrap().is_some() {
                            return;
                        }
                        let Some(a) = acts.get(next.fetch_add(1, Ordering::Relaxed)) else { return };
                        match self.act(a, &mut w, have) {
                            Ok((root, d)) => {
                                let mut g = self.done.lock().unwrap();
                                let t = g.entry(root).or_default();
                                self.watch.done.fetch_add(d.written + d.retimed, Ordering::Relaxed);
                                self.watch.bytes.fetch_add(d.bytes, Ordering::Relaxed);
                                t.written += d.written;
                                t.bytes += d.bytes;
                                t.unlinked += d.unlinked;
                                t.retimed += d.retimed;
                            }
                            Err(e) if e.is::<crate::datagen::Halted>() => return,
                            Err(e) => {
                                err.lock().unwrap().get_or_insert(e);
                                return;
                            }
                        }
                    }
                };
                let failed = |e| {
                    err.lock().unwrap_or_else(|p| p.into_inner()).get_or_insert(e);
                };
                if let Err(e) = crate::datagen::thread_in(s, "a writer", move || crate::datagen::caught(body).unwrap_or_else(failed)) {
                    failed(e);
                    break;
                }
            }
        });
        err.into_inner().unwrap().map_or(Ok(()), Err)
    }

    fn act(&self, a: &Act<'_>, w: &mut crate::datagen::WholeWriter, have: &Table) -> Result<(String, Done)> {
        let mut d = Done::default();
        let p = match *a {
            Act::Write(p, e) | Act::Times(p, e) => {
                let full = self.place.endpoints.path(self.place.root, p);
                // believed there, and gone (a run whose log ended before it removed it): written
                if matches!(a, Act::Times(..)) && full.try_exists().with_context(|| full.display().to_string())? {
                    d.retimed = 1;
                } else {
                    let seed = crate::payload::object_seed(e.seed, p);
                    w.write(&full, &self.mode, e.size.max(0) as u64, &|b| crate::payload::block_seed(seed, 0, b))?;
                    d.written = 1;
                    d.bytes = e.size.max(0) as u64;
                }
                set_times(&full, self.base, e.atime, e.mtime)?;
                p
            }
            Act::Unlink(p) => {
                let full = self.place.endpoints.path(self.place.root, p);
                match std::fs::remove_file(&full) {
                    Ok(()) => d.unlinked = 1,
                    Err(e) if e.kind() == std::io::ErrorKind::NotFound => {}
                    Err(e) if e.kind() == std::io::ErrorKind::IsADirectory && !have.files.contains_key(p) => self.made.lock().unwrap().push(p.to_string()),
                    Err(e) => return Err(e).with_context(|| format!("unlinking {}", full.display())),
                }
                p
            }
        };
        Ok((root_of(self.roots, p).unwrap_or_default().to_string(), d))
    }

    fn unlink(&self, gone: &[String], have: &Table) -> Result<()> {
        self.each(&gone.iter().map(|p| Act::Unlink(p)).collect::<Vec<_>>(), have)
    }

    /// Directories the history before left, or a run made, and `want` does not hold go when empty
    /// (a stray directory is read by nothing, but costs a lookup). On a shared root another host
    /// may want one of them: it makes it again as it writes, after this.
    fn prune(&self, want: &Table, have: &Table) {
        let made = self.made.lock().unwrap();
        let mut stray: Vec<&String> = have.dirs.keys().chain(made.iter()).collect();
        // deepest first, so a directory is empty when its turn comes
        stray.sort_by_key(|d| std::cmp::Reverse(d.matches('/').count()));
        for d in stray {
            if !want.dirs.contains_key(d) && self.roots.iter().all(|r| r != d) {
                let _ = std::fs::remove_dir(self.place.endpoints.path(self.place.root, d));
            }
        }
    }

    /// Each file of `want`: only given its times when `have` holds it alike and no run `named` it,
    /// else written; oldest first, so a system that tiers or caches by age sees the files come in
    /// that order, each file's times set right after it. The directories first, their times last.
    fn write(&self, want: &Table, have: &Table, named: &HashSet<String>) -> Result<()> {
        let mut acts: Vec<Act<'_>> = want
            .files
            .iter()
            .map(|(p, w)| match have.files.get(p) {
                Some(h) if h.size == w.size && h.seed == w.seed && !named.contains(p) => Act::Times(p, w),
                _ => Act::Write(p, w),
            })
            .collect();
        acts.sort_by_key(|a| match a {
            Act::Write(_, e) | Act::Times(_, e) => e.mtime,
            Act::Unlink(_) => i64::MIN,
        });
        // every directory, the ones the history left empty too
        for d in want.dirs.keys() {
            let full = self.place.endpoints.path(self.place.root, d);
            std::fs::create_dir_all(&full).with_context(|| format!("creating {}", full.display()))?;
        }
        let written = self.each(&acts, have);
        self.watch.notes.lock().unwrap().extend(self.mode.take_notes());
        written?;
        if self.mode.halted() {
            return Ok(());
        }
        let mut dirs: Vec<(&String, &i64)> = want.dirs.iter().collect();
        // deepest first, so a parent's time is set after its children change it
        dirs.sort_by_key(|(d, _)| std::cmp::Reverse(d.matches('/').count()));
        for (d, t) in dirs {
            set_times(&self.place.endpoints.path(self.place.root, d), self.base, *t, *t)?;
        }
        Ok(())
    }
}

/// What `aeiou datagen` did to the state roots, a line each.
pub struct Made {
    pub lines: Vec<String>,
}

/// The model of a plan a manifest names, built again from its parameters, seed, and replicas:
/// the abstract must be the one given (its hash), since only the parameters are recorded.
fn model_of_plan<'a>(loaded: &'a crate::Loaded, plan: &Value) -> Result<&'a Model<'a>> {
    if plan["ast_sha256"].as_str() != Some(loaded.sha256.as_str()) {
        bail!("made for another abstract (sha256 {}); this one is {}: empty the root, or run datagen with the abstract it names", plan["ast_sha256"], loaded.sha256);
    }
    // as a parameter file gives them, since `--param` refuses the ones a person may not set; the
    // run's scale is the runner's own (`--replicas`), not a parameter given
    let values: BTreeMap<String, Value> = plan["params"]
        .as_object()
        .map(|o| o.iter().filter(|(k, _)| !matches!(k.as_str(), "replicas" | "gpus")).map(|(k, v)| (k.clone(), v.clone())).collect())
        .unwrap_or_default();
    let set = crate::eval::ParamSet {
        path: MANIFEST.into(),
        sha256: String::new(),
        abstract_name: loaded.ast.name.clone(),
        ast_sha256: None,
        doc: None,
        states: values.keys().map(|k| (k.clone(), crate::eval::State::Default)).collect(),
        values,
        keep: Default::default(),
    };
    let cfg = Box::leak(Box::new(Config {
        seed: plan["seed"].as_u64().ok_or_else(|| anyhow!("its manifest has no seed"))?,
        replicas: plan["replicas"].as_i64().ok_or_else(|| anyhow!("its manifest has no replicas"))?,
        overrides: vec![],
        sets: vec![set],
        st_blksize: Default::default(),
        hosts: plan["hosts"].as_i64().unwrap_or(1),
    }));
    let params = Box::leak(Box::new(Params::new(&loaded.ast, cfg)?));
    let model = Box::leak(Box::new(build_model(&loaded.ast, cfg, params)?));
    Ok(model)
}

/// Whether `state` is what an earlier aeiou made of instances that share names, which is in no table:
/// every name an instance's own history leaves is believed to be there, and no file as it should be.
fn made_earlier(loaded: &crate::Loaded, state: &Value) -> Result<bool> {
    Ok(state["aeiou_state"].as_u64().unwrap_or(1) < FORMAT && shares_names(model_of_plan(loaded, &state["plan"])?)?)
}

/// `plan`'s key of the table of what `state` left, of the instances of `split`.
fn table_key(state: &Value, split: Split, earlier: bool) -> (String, Split) {
    (format!("{}{}", state["plan"], if earlier { " earlier" } else { "" }), split)
}

/// The run's directory a dirty marker names, and its order log.
fn marked_run(dirty: &Value) -> (Option<PathBuf>, Option<PathBuf>) {
    let run = dirty["run"].as_str().map(PathBuf::from);
    let order = run.as_ref().map(|r| r.join("order")).filter(|o| o.is_dir());
    (run, order)
}

/// A new fill, rank 0's to draw: its id, its start (ns since the epoch), and, with several hosts,
/// the name of the probe rank 0 leaves at each root while they look (`Probes`), so each host learns
/// which roots it shares with rank 0.
fn new_fill(several: bool) -> Value {
    let id = format!("{:016x}", crate::claim::random());
    json!({"id": id, "start": unix_ns().to_string(), "probe": several.then(|| format!("{PROBE}{id}"))})
}

/// The directory `up` levels above `dir`, `.` where a relative one has no more.
fn above(dir: &Path, up: usize) -> PathBuf {
    let a = dir.ancestors().nth(up).unwrap_or(Path::new(""));
    if a.as_os_str().is_empty() { ".".into() } else { a.into() }
}

/// Refuse, on every host alike, a root that is not one directory to them all: each would write its
/// share where the others' is not, under one manifest that says the dataset is whole (RC5: a mount
/// missing on one host; RC6: a run's output too). Rank 0 leaves a probe there, or, making nothing, in the nearest directory
/// above that exists, while the others look. `roots` by what names each in the refusal: rank 0's
/// are all of them, another host's those it asks about.
pub fn one_place(roots: &[(String, PathBuf)], ranks: i64, rank: i64, talk: &dyn Talk, watch: &Watch) -> Result<()> {
    if ranks <= 1 {
        return Ok(());
    }
    // every host is here before the probe is: one stopped as it waits for them leaves none
    if round(talk, watch, ranks, json!({}))?.is_none() {
        return Ok(());
    }
    let mut probes = Probes::default();
    let mut left = Value::Null;
    if rank == 0 {
        let name = format!("{PROBE}{:016x}", crate::claim::random());
        let ups: Vec<usize> = roots.iter().map(|(_, d)| (0..).find(|u| above(d, *u).is_dir() || d.ancestors().nth(*u).is_none()).unwrap_or(0)).collect();
        let mut at: Vec<PathBuf> = roots.iter().zip(&ups).map(|((_, d), u)| above(d, *u)).collect();
        at.sort();
        at.dedup();
        probes.place(&at, &name)?;
        left = json!({"name": name, "up": roots.iter().zip(ups).map(|((r, _), u)| (r.clone(), json!(u))).collect::<serde_json::Map<_, _>>()});
    }
    let Some(docs) = round(talk, watch, ranks, json!({"left": left}))? else { return Ok(()) };
    let left = &docs[&0]["left"];
    let name = left["name"].as_str().unwrap_or_default();
    let begun = std::time::Instant::now();
    let there = |dir: PathBuf| loop {
        if dir.join(name).exists() {
            return true;
        }
        if begun.elapsed() >= LOOKS || watch.halt.load(Ordering::Relaxed) {
            return false;
        }
        // an NFS client may hold that a directory rank 0 has just made is not there: one opened is
        // asked of the server again, and what was known of its names with it
        for d in dir.ancestors().collect::<Vec<_>>().into_iter().rev() {
            let _ = std::fs::File::open(d);
        }
        std::thread::sleep(std::time::Duration::from_millis(100));
    };
    let missed: Vec<String> = roots
        .iter()
        .filter(|(r, d)| !left["up"][r.as_str()].as_u64().is_some_and(|u| there(above(d, u as usize))))
        .map(|(r, d)| format!("{r}: {} on rank {rank} ({}) is not the directory rank 0 has there", d.display(), crate::run::hostname()))
        .collect();
    let Some(docs) = round(talk, watch, ranks, json!({"missed": missed}))? else { return Ok(()) };
    probes.looked();
    let missed: Vec<&str> = docs.values().flat_map(|d| d["missed"].as_array().into_iter().flatten()).filter_map(|m| m.as_str()).collect();
    if !missed.is_empty() {
        bail!("{}: the hosts work on one storage together, so each needs it at that path (a mount missing there?)", missed.join("; "));
    }
    Ok(())
}

/// How long a host looks for rank 0's probe before it says that it is not there.
const LOOKS: std::time::Duration = std::time::Duration::from_secs(10);

/// The probe's prefix (`.aeiou`, so no workload's name, V13).
pub const PROBE: &str = ".aeiou-state-probe-";

/// What this host holds at the state roots while its datagen lasts: rank 0's probe at each it sees,
/// the claims (`claim.rs`), and the directories made for them: gone when this is, the directories
/// only while empty, so a refusal leaves nothing.
#[derive(Default)]
pub(crate) struct Probes {
    files: Vec<PathBuf>,
    made: Vec<(PathBuf, PathBuf)>,
    claims: Vec<Claim>,
}

impl Probes {
    /// Make `dirs` where they are not, each this datagen's (`claim.rs`) by its fill's id.
    fn claim(&mut self, dirs: &[PathBuf], fill: &Value) -> Result<()> {
        for dir in dirs {
            if self.claims.iter().any(|c| c.at_dir() == Some(dir)) {
                continue;
            }
            if let Some(top) = dir.ancestors().take_while(|a| !a.as_os_str().is_empty() && a.try_exists().is_ok_and(|e| !e)).last() {
                self.made.push((dir.clone(), top.to_path_buf()));
            }
            std::fs::create_dir_all(dir).with_context(|| format!("creating {}", dir.display()))?;
            let me = crate::claim::owner(fill["id"].as_str().unwrap_or_default(), "aeiou datagen");
            self.claims.push(crate::claim::take(At::Dir(dir.clone()), CLAIM, me, Value::Null, &|_| false).with_context(|| format!("state root {}", dir.display()))?);
        }
        Ok(())
    }

    fn place(&mut self, dirs: &[PathBuf], name: &str) -> Result<()> {
        for dir in dirs {
            self.files.push(dir.join(name));
            std::fs::write(dir.join(name), b"").with_context(|| format!("{}", dir.join(name).display()))?;
        }
        Ok(())
    }

    /// Every host has looked: the probes go.
    fn looked(&mut self) {
        for f in self.files.drain(..) {
            let _ = std::fs::remove_file(f);
        }
    }
}

impl Drop for Probes {
    fn drop(&mut self) {
        self.looked();
        self.claims.clear();
        for (dir, top) in self.made.iter().rev() {
            crate::datagen::unmake(dir, top);
        }
    }
}

fn fill_start(fill: &Value) -> i128 {
    fill["start"].as_str().and_then(|s| s.parse().ok()).unwrap_or_else(unix_ns)
}

/// What a root's manifest says from its first change on: the plan it is going to.
#[allow(clippy::too_many_arguments)]
fn manifest(ident: &Value, r: &str, fill: &Value, ranks: i64, rotate: i64, rank: Option<i64>, shared: Option<bool>) -> Value {
    json!({
        "aeiou_state": FORMAT,
        "status": "writing",
        "root": r,
        "plan": ident,
        "fill": {"id": fill["id"], "start": fill_start(fill) as f64 / 1e9},
        "ranks": ranks, "rank_rotate": rotate,
        // shared by every host (true), one host's own (false, `rank` names it), or made by one
        // host and not probed (null)
        "shared": shared, "rank": rank,
    })
}

/// Before the first change at a root found as `found`: its manifest `m`, unfinished, naming in
/// `held` the states whose files are there.
fn begin(dir: &Path, mut m: Value, found: &Found) -> Result<()> {
    std::fs::create_dir_all(dir).with_context(|| format!("creating {}", dir.display()))?;
    let mut held: Vec<Value> = Vec::new();
    if let Found::Manifest { m: old, .. } = found {
        if !old["reset"].is_null() {
            m["reset"] = old["reset"].clone();
        }
        // the state the last run started from first (`state_of_run`), the one last going to at the end
        for s in states_of(old).into_iter().skip(1).chain([old]) {
            let s: Value = HELD.iter().map(|k| (k.to_string(), s[*k].clone())).collect::<serde_json::Map<_, _>>().into();
            if !held.contains(&s) {
                held.push(s);
            }
        }
    }
    m["held"] = json!(held);
    write_json(&dir.join(MANIFEST), &m)
}

/// The end of a root: its manifest `m` complete, with what it holds, and then its marker cleared.
#[allow(clippy::too_many_arguments)]
fn settle(dir: &Path, claims: &[Claim], mut m: Value, end: i128, hosts: Vec<Value>, files: u64, bytes: u64, fp: u64, done: &Value) -> Result<()> {
    m["status"] = json!("complete");
    m["fill"]["end"] = json!(end as f64 / 1e9);
    m["hosts"] = json!(hosts);
    m["files"] = json!(files);
    m["bytes"] = json!(bytes);
    m["fingerprint"] = json!(format!("{fp:016x}"));
    m["done"] = done.clone();
    // (a claim is taken over only by a person who said its datagen was dead)
    if !claims.iter().any(|c| c.at_dir() == Some(dir) && c.mine().unwrap_or(false)) {
        bail!("state root {}: its claim {CLAIM} was taken over while this datagen was at work, so what the root holds is not known; let the other end, and run `aeiou datagen` again", dir.display());
    }
    let marker = dir.join(DIRTY);
    match std::fs::read_to_string(&marker) {
        Ok(t) => m["reset"] = serde_json::from_str(&t).with_context(|| format!("{}", marker.display()))?,
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => {}
        Err(e) => return Err(e).with_context(|| format!("{}", marker.display())),
    }
    write_json(&dir.join(MANIFEST), &m)?;
    match std::fs::remove_file(&marker) {
        Ok(()) => Ok(()),
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => Ok(()),
        Err(e) => Err(e).with_context(|| format!("{}", marker.display())),
    }
}

/// One host's plan of a state's making, with nothing changed yet (`plan`), for `make` to carry out.
pub struct Planned {
    ident: Value,
    fill: Value,
    roots: Vec<String>,
    /// Each root's directory, what was found there, and whether every host shares it, in `roots`'
    /// order.
    found: Vec<(PathBuf, Found, bool)>,
    ranks: i64,
    rank: i64,
    rotate: i64,
    want: Table,
    have: Table,
    named: HashSet<String>,
    /// What each root this host answers for (its own; rank 0, the shared ones too, for every host)
    /// needs beyond what it holds: the root, its directory, bytes.
    pub needs: Vec<(String, PathBuf, u64)>,
}

/// `aeiou datagen` for one host's share of the state roots (`rank` of `ranks`, the run's split
/// rotated by `rotate`), before the start gate: every root inspected while no host has written,
/// since a root they share holds another host's files without a manifest once the writes begin; the
/// tables walked; and the hosts agreed on the fill and on which roots they share (a root this host
/// does not share with rank 0, whose probe is not there, is its own). Every refusal a host can make
/// comes from here. `None` when the datagen is stopping.
#[allow(clippy::too_many_arguments)]
pub fn plan(loaded: &crate::Loaded, cfg: &Config, model: &Model<'_>, place: &Place<'_>, ranks: i64, rank: i64, rotate: i64, talk: &dyn Talk, watch: &Watch, log: &mut impl Write) -> Result<Option<Planned>> {
    let roots = roots(&loaded.ast)?;
    let dirs: Vec<PathBuf> = roots.iter().map(|r| place.endpoints.path(place.root, r)).collect();
    let several = ranks > 1;
    let mut fill = if rank == 0 { new_fill(several) } else { Value::Null };
    let mut held = watch.held.lock().unwrap();
    if rank == 0 {
        // claimed before they are looked at, so what is found stays so until this datagen ends
        held.claim(&dirs, &fill)?;
        if let Some(name) = fill["probe"].as_str() {
            held.place(&dirs, name)?;
        }
    }
    let Some(docs) = round(talk, watch, ranks, json!({"fill": fill}))? else { return Ok(None) };
    fill = docs[&0]["fill"].clone();
    let sees = |dir: &PathBuf| fill["probe"].as_str().map_or(Ok(false), |p| dir.join(p).try_exists().with_context(|| format!("state root {}", dir.display())));
    let saw: serde_json::Map<String, Value> = roots.iter().zip(&dirs).map(|(r, dir)| Ok((r.clone(), json!(sees(dir)?)))).collect::<Result<_>>()?;
    let Some(docs) = round(talk, watch, ranks, json!({"saw": saw}))? else { return Ok(None) };
    held.looked();
    let shared = shared_roots(&roots, &docs)?;
    if rank != 0 {
        let own: Vec<PathBuf> = dirs.iter().zip(&shared).filter(|(_, s)| !**s).map(|(d, _)| d.clone()).collect();
        held.claim(&own, &fill)?;
    }
    drop(held);
    let seen = inspect_roots(loaded, place)?;
    let ident = identity(loaded, cfg, place.compress)?;
    let found: Vec<(PathBuf, Found, bool)> = dirs.into_iter().zip(seen).zip(shared).map(|((d, f), s)| (d, f, s)).collect();
    // a run of an abstract with no timeline of run order names what its plan names
    let planned = loaded.ast.actors.values().all(|a| !crate::ast::body_has_run_order(&a.body));
    // the names of the plan of each run that left a root dirty, where no log of it is read: by the
    // plan that run ran, which need not be this one (its names walked with its table when it is)
    let mine: Split = (ranks, rank, rotate);
    let mut ran_names: HashMap<(String, Split), HashSet<String>> = HashMap::new();
    let unlogged = |dirty: &Value| planned || marked_run(dirty).1.is_none();
    let here = found.iter().any(|(_, f, s)| matches!(f, Found::Manifest { m, dirty: Some(d) } if unlogged(d) && state_of_run(m)["plan"] == ident && split_of(state_of_run(m), *s, mine) == mine));
    let mut names = HashSet::new();
    let any_shared = found.iter().any(|(_, _, s)| *s);
    let shared_dirs: Vec<bool> = found.iter().map(|(_, _, s)| *s).collect();
    let in_shared = |p: &str| roots.iter().zip(&shared_dirs).any(|(r, s)| *s && root_of(&roots, p) == Some(r.as_str()));
    let mut want = canonical(model, &roots, ranks, rank, rotate, here.then_some(&mut names))?;
    if any_shared && reconcile(talk, watch, ranks, rank, &in_shared, &mut want, NAMES_A_ROUND)?.is_none() {
        return Ok(None);
    }
    want.dead = None;
    if here {
        ran_names.insert((ident.to_string(), mine), names);
    }
    // each root's belief and its named paths
    // (the tables of the states of a shared root, one manifest to every host, are finished by all of
    // them together, in its order)
    let mut olds: HashMap<(String, Split), Table> = HashMap::new();
    let mut finished: HashSet<(String, Split)> = HashSet::from([(ident.to_string(), mine)]);
    let mut have = Table::default();
    let mut named = HashSet::new();
    for (r, (dir, f, shared)) in roots.iter().zip(&found) {
        let Found::Manifest { m, dirty } = f else { continue };
        let unfinished = m["status"] != "complete";
        if unfinished {
            writeln!(log, "state root {}: its last datagen did not finish ({}); every file it may have left is written again or removed", dir.display(), m["status"])?;
        }
        for state in states_of(m) {
            let (plan, split) = (&state["plan"], split_of(state, *shared, mine));
            let earlier = made_earlier(loaded, state)?;
            let key = table_key(state, split, earlier);
            if !olds.contains_key(&key) {
                let t = if *plan == ident && split == mine && !earlier {
                    want.clone()
                } else {
                    let om = model_of_plan(loaded, plan).with_context(|| format!("state root {}", dir.display()))?;
                    left_by(om, &roots, split, None, !earlier && shares_names(om)?)?
                };
                olds.insert(key.clone(), t);
            }
            if *shared && !earlier && finished.insert(key.clone()) && reconcile(talk, watch, ranks, rank, &in_shared, olds.get_mut(&key).unwrap(), NAMES_A_ROUND)?.is_none() {
                return Ok(None);
            }
            let old = &olds[&key];
            // nor are its bytes those of another ratio, which nothing in the tables says
            let unfinished = unfinished || earlier || plan["compress"] != ident["compress"];
            for (p, e) in old.files.iter().filter(|(p, _)| root_of(&roots, p) == Some(r.as_str())) {
                if unfinished {
                    named.insert(p.clone());
                }
                have.files.insert(p.clone(), e.clone());
            }
            for (d, t) in old.dirs.iter().filter(|(d, _)| root_of(&roots, d) == Some(r.as_str())) {
                have.dirs.insert(d.clone(), *t);
            }
        }
        if let Some(dirty) = dirty {
            let (run, order) = marked_run(dirty);
            let ran = &state_of_run(m)["plan"];
            let split = split_of(state_of_run(m), *shared, mine);
            let key = (ran.to_string(), split);
            let old = &olds[&table_key(state_of_run(m), split, made_earlier(loaded, state_of_run(m))?)];
            let mut logged = None;
            if let (false, Some(o)) = (planned, &order) {
                logged = Some(named_by_run(model_of_plan(loaded, ran)?, &roots, split.0, split.1, split.2, o)?);
            }
            let whole = matches!(logged, Some((_, None)));
            if !whole && !ran_names.contains_key(&key) {
                let mut names = HashSet::new();
                canonical(model_of_plan(loaded, ran)?, &roots, split.0, split.1, split.2, Some(&mut names))?;
                ran_names.insert(key.clone(), names);
            }
            let paths = match logged {
                Some((names, None)) => names,
                Some((names, Some(why))) => {
                    writeln!(
                        log,
                        "state root {}: the order log of the run that changed it does not tell all it did ({why}): every path the plan names is checked too, and a path only that run named past its log stays, read by nothing",
                        dir.display()
                    )?;
                    names.iter().chain(&ran_names[&key]).chain(old.files.keys()).cloned().collect()
                }
                None if planned => ran_names[&key].clone(),
                None => {
                    writeln!(
                        log,
                        "state root {}: the run that changed it left its order log in {}, which is not there: every path the plan names is checked instead, and a path only that run named stays, read by nothing, until a run's check after it finds it",
                        dir.display(),
                        run.map(|r| r.join("order").display().to_string()).unwrap_or_else(|| "a directory the marker does not name".into())
                    )?;
                    ran_names[&key].iter().chain(old.files.keys()).cloned().collect()
                }
            };
            named.extend(paths.into_iter().filter(|p| root_of(&roots, p) == Some(r.as_str())));
        }
    }
    // the bytes each root needs: what it is to hold less what it does, by its manifest, or, of one
    // whose datagen did not finish, by its files' sizes; a shared root's summed over the hosts
    let mut bytes = serde_json::Map::new();
    let mut held = serde_json::Map::new();
    for (r, (_, f, shared)) in roots.iter().zip(&found) {
        bytes.insert(r.clone(), json!(want.count(&roots, r).1));
        if let Found::Manifest { m, .. } = f {
            if m["status"] != "complete" {
                let size = |p: &String| std::fs::metadata(place.endpoints.path(place.root, p)).map_or(0, |m| m.len());
                let n: u64 = have.files.keys().filter(|p| root_of(&roots, p) == Some(r.as_str())).map(size).sum();
                held.insert(r.clone(), json!(n));
            } else if rank == 0 || !shared {
                held.insert(r.clone(), m["bytes"].clone());
            }
        }
    }
    let Some(docs) = round(talk, watch, ranks, json!({"bytes": bytes, "held": held}))? else { return Ok(None) };
    let mut needs = Vec::new();
    for (r, (dir, _, shared)) in roots.iter().zip(&found) {
        let sum = |k: &str| docs.iter().filter(|(q, _)| *shared || **q == rank).map(|(_, d)| d[k][r.as_str()].as_u64().unwrap_or(0)).sum::<u64>();
        if rank == 0 || !shared {
            needs.push((format!("{r}/"), dir.clone(), sum("bytes").saturating_sub(sum("held"))));
        }
    }
    watch.files.store(want.files.len() as u64, Ordering::Relaxed);
    Ok(Some(Planned { ident, fill, roots, found, ranks, rank, rotate, want, have, named, needs }))
}

impl Planned {
    /// Fill, reset, or move each root to the plan's state, the module's steps 2 to 4: this host's
    /// share, and, of a root of its own, its complete manifest; rank 0 writes the rest (`finish`).
    /// Every host calls it, in a datagen that is stopping too, since they meet in `talk`'s rounds.
    /// Returns this host's part, for rank 0 (null when the datagen stopped).
    pub fn make(mut self, place: &Place<'_>, talk: &dyn Talk, watch: &Watch) -> Result<Value> {
        let (ranks, rank, rotate) = (self.ranks, self.rank, self.rotate);
        if watch.halt.load(Ordering::Relaxed) {
            round(talk, watch, ranks, json!({}))?;
            return Ok(Value::Null);
        }
        let base = |r: &str, shared: bool| manifest(&self.ident, r, &self.fill, ranks, rotate, (!shared && ranks > 1).then_some(rank), (ranks > 1).then_some(shared));
        for (r, (dir, f, shared)) in self.roots.iter().zip(&self.found) {
            if rank == 0 || !shared {
                begin(dir, base(r, *shared), f)?;
            }
        }
        let (roots, want, have, named) = (&self.roots, &self.want, &self.have, &mut self.named);
        let mut gone: Vec<String> = have.files.keys().chain(named.iter().filter(|p| !have.files.contains_key(*p))).filter(|p| !want.files.contains_key(*p)).cloned().collect();
        // (the first round of either says every manifest is there)
        if self.found.iter().any(|(_, _, s)| *s) {
            let in_shared = |p: &str| roots.iter().zip(&self.found).any(|(r, (_, _, s))| *s && root_of(roots, p) == Some(r.as_str()));
            if agree(talk, watch, ranks, rank, &in_shared, want, named, &mut gone, NAMES_A_ROUND)?.is_none() {
                return Ok(Value::Null);
            }
        } else if round(talk, watch, ranks, json!({}))?.is_none() {
            return Ok(Value::Null);
        }
        // opened before the first change: a write lost after it was taken is told to these
        let flushes = self.found.iter().map(|(dir, _, _)| crate::datagen::Flush::open(dir)).collect::<Result<Vec<_>>>()?;
        let work = Work::new(place, roots, fill_start(&self.fill), watch);
        work.unlink(&gone, have)?;
        if round(talk, watch, ranks, json!({}))?.is_none() {
            return Ok(Value::Null);
        }
        work.prune(want, have);
        if round(talk, watch, ranks, json!({}))?.is_none() {
            return Ok(Value::Null);
        }
        work.write(want, have, named)?;
        if watch.halt.load(Ordering::Relaxed) {
            return Ok(Value::Null);
        }
        let done = work.done.into_inner().unwrap();
        // what `O_DIRECT` left to the page cache, the times, and the unlinks, before any manifest says so
        for f in &flushes {
            f.sync()?;
        }
        let end = unix_ns();
        let mut parts = Vec::new();
        for (r, (dir, _, shared)) in roots.iter().zip(&self.found) {
            let (files, bytes) = want.count(roots, r);
            let fp = want.fingerprint(roots, r);
            let d = done.get(r.as_str()).cloned().unwrap_or_default();
            let mut m = base(r, false);
            m["gone"] = json!(put_sorted(&want.gone));
            let dj = json!({"written": d.written, "bytes_written": d.bytes, "unlinked": d.unlinked, "retimed": d.retimed});
            if rank != 0 && !shared {
                settle(dir, &watch.held.lock().unwrap().claims, m, end, vec![host_record(rank)], files, bytes, fp, &dj)?;
            }
            parts.push(json!({"root": r, "dir": dir, "gone": put_sorted(&want.gone), "shared": shared, "files": files, "bytes": bytes, "fingerprint": fp.to_string(), "done": dj, "end": end.to_string()}));
        }
        Ok(json!({"host": host_record(rank), "roots": parts, "fill": self.fill}))
    }
}

fn unknown(dir: &Path, n: usize) -> String {
    let mark = if dir.join(DIRTY).exists() { format!(" (and {DIRTY}, a run's mark)") } else { String::new() };
    format!("state root {}: {n} entries{mark} and no {MANIFEST}: what it holds cannot be known; remove the directory or name another root", dir.display())
}

/// What each state root is, in `roots` order, and the refusal that alone decides.
fn inspect_roots(loaded: &crate::Loaded, place: &Place<'_>) -> Result<Vec<Found>> {
    let mut found = Vec::new();
    for r in roots(&loaded.ast)? {
        let dir = place.endpoints.path(place.root, &r);
        let f = inspect(&dir)?;
        if let Found::Unknown(n) = f {
            bail!("{}", unknown(&dir, n));
        }
        found.push(f);
    }
    Ok(found)
}

/// Rank 0, once every host's part is in (`parts`, by rank): each root every other host shares
/// gets one manifest of every host's files; a root no other host shares is rank 0's own. Returns a line a root.
pub fn finish(loaded: &crate::Loaded, cfg: &Config, place: &Place<'_>, ranks: i64, rotate: i64, parts: &BTreeMap<i64, Value>, watch: &Watch) -> Result<Vec<String>> {
    let ident = identity(loaded, cfg, place.compress)?;
    let mine = parts.get(&0).ok_or_else(|| anyhow!("rank 0's own part of the state is missing"))?;
    let fill = &mine["fill"];
    let hosts: Vec<Value> = parts.values().map(|p| p["host"].clone()).collect();
    let mut lines = Vec::new();
    for root in mine["roots"].as_array().into_iter().flatten() {
        let r = root["root"].as_str().unwrap_or_default();
        let dir = place.endpoints.path(place.root, r);
        let of = |p: &Value| p["roots"].as_array().and_then(|v| v.iter().find(|x| x["root"] == root["root"]).cloned()).unwrap_or(Value::Null);
        let others: Vec<Value> = parts.iter().filter(|(k, _)| **k != 0).map(|(_, p)| of(p)).collect();
        let n = |v: &Value, k: &str| v[k].as_u64().unwrap_or(0);
        let shared = (ranks > 1).then(|| root["shared"] == true);
        let all: Vec<&Value> = std::iter::once(root).chain(others.iter()).collect();
        let (with, hosts_of) = if shared == Some(true) { (all.clone(), hosts.clone()) } else { (vec![root], vec![mine["host"].clone()]) };
        let files: u64 = with.iter().map(|v| n(v, "files")).sum();
        let bytes: u64 = with.iter().map(|v| n(v, "bytes")).sum();
        let fp = with.iter().fold(0u64, |a, v| a.wrapping_add(v["fingerprint"].as_str().and_then(|s| s.parse().ok()).unwrap_or(0)));
        let sum = |k: &str| with.iter().map(|v| n(&v["done"], k)).sum::<u64>();
        let dj = json!({"written": sum("written"), "bytes_written": sum("bytes_written"), "unlinked": sum("unlinked"), "retimed": sum("retimed")});
        let end = with.iter().filter_map(|v| v["end"].as_str().and_then(|s| s.parse::<i128>().ok())).max().unwrap_or_else(unix_ns);
        let rank = (shared == Some(false)).then_some(0);
        let mut m = manifest(&ident, r, fill, ranks, rotate, rank, shared);
        let gone = with.iter().map(|v| take_names(&v["gone"])).collect::<Result<Vec<_>>>()?;
        m["gone"] = json!(put_sorted(&gone.into_iter().flatten().collect()));
        settle(&dir, &watch.held.lock().unwrap().claims, m, end, hosts_of, files, bytes, fp, &dj)?;
        let whose = match shared {
            Some(true) => format!("shared by all {ranks} hosts"),
            Some(false) => "rank 0's own; each other host wrote its own".to_string(),
            None => "one host's".to_string(),
        };
        lines.push(format!(
            "state {} ({whose}): {files} files, {} at time zero; {} written ({}), {} unlinked, {} given their times only",
            dir.display(),
            crate::dryrun::human_bytes(bytes),
            n(&dj, "written"),
            crate::dryrun::human_bytes(n(&dj, "bytes_written")),
            n(&dj, "unlinked"),
            n(&dj, "retimed")
        ));
    }
    Ok(lines)
}

/// `aeiou datagen` of the state on one host: `plan`, `make`, and `finish`.
pub fn make(loaded: &crate::Loaded, cfg: &Config, model: &Model<'_>, place: &Place<'_>, ranks: i64, rank: i64, rotate: i64, log: &mut impl Write) -> Result<Made> {
    let watch = Watch::default();
    let planned = plan(loaded, cfg, model, place, ranks, rank, rotate, &Alone, &watch, log)?.expect("nothing stops it");
    let part = planned.make(place, &Alone, &watch)?;
    let lines = finish(loaded, cfg, place, ranks, rotate, &BTreeMap::from([(0, part)]), &watch)?;
    Ok(Made { lines })
}

/// A state root as the run's check found it: where, the fill that made it (`None`, an empty root
/// of a plan with no history), and whether every host shares it (`Some(false)`: this host's own;
/// `None`: made by one host and not probed).
#[derive(Debug, Clone)]
pub struct Root {
    pub dir: PathBuf,
    pub fill: Option<Value>,
    pub shared: Option<bool>,
    /// The sha256 of its manifest's canonical JSON, the state's identity in the run's report
    /// (P7 (g)); `None` for an empty root.
    pub manifest_sha256: Option<String>,
    /// The manifest's `gone` (`less_gone`).
    pub gone: Vec<u64>,
    /// Of an empty root, the manifest `mark` leaves: what datagen would have made of it, so the
    /// next datagen can reset what the run did.
    pub empty: Option<Value>,
}

/// The manifest of the empty state of plan `ident` at root `r`, one host's of several until another
/// finds it (`mark`). Its fill's id is the plan's, so hosts that cannot see each other's agree on it.
fn empty_state(ident: &Value, r: &str, ranks: i64, rank: i64, rotate: i64) -> Value {
    let now = unix_ns();
    let several = ranks > 1;
    let fill = json!({"id": &crate::canon::sha256_hex(ident)[..16], "start": now.to_string()});
    let mut m = manifest(ident, r, &fill, ranks, rotate, several.then_some(rank), several.then_some(false));
    m["status"] = json!("complete");
    m["fill"]["end"] = json!(now as f64 / 1e9);
    m["hosts"] = json!([host_record(rank)]);
    m["files"] = json!(0);
    m["bytes"] = json!(0);
    m["fingerprint"] = json!(format!("{:016x}", 0));
    m["gone"] = json!(put_sorted(&Default::default()));
    m["done"] = json!({"written": 0, "bytes_written": 0, "unlinked": 0, "retimed": 0});
    m
}

/// At `aeiou run`'s gate, on each host (`rank` of `ranks`, rotated by `rotate`): each state root
/// it sees holds a complete state of this plan and no dirty marker, or is empty when the plan's
/// state is (no window has a history); a root that is one host's own (or made by one host and not
/// probed) was made by this host, at this rank, among as many hosts, at this rotation; one fill
/// among all of them. Then `mark` makes them dirty. Every host's fills go in the run's identity,
/// which the coordinator holds equal on every host.
#[allow(clippy::too_many_arguments)]
pub fn check(loaded: &crate::Loaded, cfg: &Config, model: &Model<'_>, place: &Place<'_>, ranks: i64, rank: i64, rotate: i64) -> Result<Vec<Root>> {
    let roots = roots(&loaded.ast)?;
    let ident = identity(loaded, cfg, place.compress)?;
    let history = crate::vm::window_history(model)? > 0;
    let me = host_record(rank);
    let mut out = Vec::new();
    for r in &roots {
        let dir = place.endpoints.path(place.root, r);
        match inspect(&dir)? {
            Found::Empty if !history => out.push(Root { dir, fill: None, shared: Some(true), manifest_sha256: None, gone: vec![], empty: Some(empty_state(&ident, r, ranks, rank, rotate)) }),
            Found::Empty => bail!("state root {}: empty, and this plan's state at time zero is not: run `aeiou datagen` with this abstract and these options first", dir.display()),
            Found::Unknown(n) => bail!("{}", unknown(&dir, n)),
            // a shared root's marker is rank 0's to judge, as rank 0 alone writes it: another
            // host may come to its check after rank 0 has marked it for this very run
            Found::Manifest { dirty: Some(d), m } if !(rank != 0 && m["shared"] == true) => {
                at_work(&dir)?;
                bail!(
                    "state root {}: changed by the run in {}, and not reset since: run `aeiou datagen` with this abstract and these options to reset it",
                    dir.display(),
                    d["run"].as_str().unwrap_or("an unnamed directory")
                )
            }
            Found::Manifest { m, .. } => {
                if m["status"] != "complete" {
                    at_work(&dir)?;
                    bail!("state root {}: its datagen did not finish ({}): run `aeiou datagen` again", dir.display(), m["status"]);
                }
                if m["aeiou_state"].as_u64().unwrap_or(1) < FORMAT && shares_names(model)? {
                    bail!("state root {}: made by an earlier aeiou, whose state of several instances that share names is not this one's: run `aeiou datagen` with this abstract and these options", dir.display());
                }
                if !crate::payload::same(&m["plan"], &ident) {
                    let mut diffs = Vec::new();
                    crate::payload::diff(&m["plan"], &ident, "", &mut diffs);
                    bail!("state root {}: made for another plan ({}): run `aeiou datagen` with this abstract and these options, which writes only the difference", dir.display(), diffs.join("; "));
                }
                let shared = m["shared"].as_bool();
                if shared != Some(true) {
                    // one host's files: this host's, at this place among these hosts
                    let maker = &m["hosts"][0];
                    let at = m["rank"].as_i64().unwrap_or(0);
                    let same = maker["host"] == me["host"] && maker["machine_id"] == me["machine_id"] && at == rank && m["ranks"].as_i64() == Some(ranks) && m["rank_rotate"].as_i64() == Some(rotate);
                    if !same {
                        bail!(
                            "state root {}: holds the files of {} (machine {}) as rank {at} of {} at rotation {}, not this host's ({}) as rank {rank} of {ranks} at rotation {rotate}: a root not every host sees is made by `aeiou datagen` on the run's own hosts, in the same ranks",
                            dir.display(),
                            maker["host"].as_str().unwrap_or("?"),
                            maker["machine_id"].as_str().unwrap_or("?"),
                            m["ranks"],
                            m["rank_rotate"],
                            me["host"].as_str().unwrap_or("?")
                        );
                    }
                }
                out.push(Root { dir, fill: Some(m["fill"].clone()), shared, gone: take_names(&m["gone"])?, manifest_sha256: Some(crate::canon::sha256_hex(&m)), empty: None });
            }
        }
    }
    let ids: HashSet<&str> = out.iter().filter_map(|x| x.fill.as_ref().and_then(|f| f["id"].as_str())).collect();
    if ids.len() > 1 {
        bail!("the state roots were made by {} datagens, not one (fill ids {}): run `aeiou datagen` over all of them", ids.len(), ids.into_iter().collect::<Vec<_>>().join(", "));
    }
    Ok(out)
}

/// Refuse a root another run or a datagen is at work on, by its claim: what else its manifest or
/// marker says of it is of the moment.
fn at_work(dir: &Path) -> Result<()> {
    match crate::claim::in_use(&At::Dir(dir.to_path_buf()), CLAIM).with_context(|| format!("state root {}", dir.display()))? {
        Some(why) => bail!("state root {}: {why}", dir.display()),
        None => Ok(()),
    }
}

/// The changes of names a run gives the gate after it, by the state it began from: a name an
/// instance's own history leaves alive and another's removed later (the manifest's `gone`) was not
/// there, so it is not a change made before the run.
pub fn less_gone(roots: &[Root], changes: &mut Vec<crate::gate::Mutation>) {
    let gone: HashSet<u64> = roots.iter().flat_map(|r| r.gone.iter().copied()).collect();
    if !gone.is_empty() {
        changes.retain(|m| m.issued != crate::gate::BEFORE || !gone.contains(&m.name));
    }
}

/// The fill ids a host's check found, for the run's identity: equal on every host.
pub fn fills(roots: &[Root]) -> Vec<String> {
    let mut v: Vec<String> = roots.iter().filter_map(|x| x.fill.as_ref().and_then(|f| f["id"].as_str()).map(String::from)).collect();
    v.sort();
    v.dedup();
    v
}

/// The roots `mark` marked. Dropped before `started`, it takes the markers back: the gate did not
/// open, whatever failed first, and no op of the run was issued. A marker that cannot be removed
/// stays, and the state is reset as after a run.
#[derive(Default)]
pub struct Marked<'r> {
    pub roots: Vec<&'r Root>,
    /// The empty roots given a manifest, which goes too.
    empties: Vec<&'r Root>,
    /// The roots' claims (`claim.rs`), each taken before anything is written there and held to the
    /// run's end.
    claims: Vec<Claim>,
    /// The marker, and whether the gate opened.
    marker: Value,
    began: bool,
}

impl Marked<'_> {
    /// The gate opened: ops may have been issued, and the markers stay.
    pub fn started(&mut self) {
        self.roots.clear();
        self.empties.clear();
        self.began = true;
    }

    /// After the run: that every root is still its own. One a person said was a dead run's while
    /// this one lived may have been reset under it: it is marked again, and the run is no result.
    pub fn still_held(&self) -> Result<()> {
        for c in &self.claims {
            let Some(dir) = c.at_dir() else { continue };
            if c.mine().with_context(|| format!("state root {}", dir.display()))? {
                continue;
            }
            if !dir.join(DIRTY).exists() {
                write_json(&dir.join(DIRTY), &self.marker)?;
            }
            bail!("state root {}: its claim {CLAIM} was taken over while this run was at work, so the state may have been changed under it: the run is invalid, and the root is marked dirty: run `aeiou datagen` to reset it", dir.display());
        }
        Ok(())
    }
}

impl Drop for Marked<'_> {
    fn drop(&mut self) {
        if self.began {
            // (a run that failed: its error is what is said)
            let _ = self.still_held();
        }
        for x in &self.roots {
            let _ = std::fs::remove_file(x.dir.join(DIRTY));
        }
        for x in &self.empties {
            let _ = std::fs::remove_file(x.dir.join(MANIFEST));
        }
    }
}

/// Mark each state root this host is to mark dirty before the run's first op (rank 0 the shared
/// ones, every host its own): the run's directory, which holds its order log, so a reset finds
/// it unasked. An empty root is first given the manifest datagen would have (RC4 review: with the
/// mark alone, what the run left could be reset by no datagen). Of several hosts rank 0 marks
/// first and the others after it (`Tcp::others_checked`), so one that finds rank 0's manifest at
/// an empty root shares it, and writes there that it is shared; one that does not marks its own.
/// Of two runs begun together that both found a root clean, one has its claim and the other is
/// refused before it writes there (2026-12-30, RC5: the one that failed took the other's marker
/// back, and the state that run changed passed as clean).
pub fn mark<'r>(roots: &'r [Root], rank: i64, run_dir: Option<&Path>) -> Result<Marked<'r>> {
    let marker = json!({"aeiou_state_dirty": FORMAT, "run": run_dir.map(|p| p.display().to_string()), "host": crate::run::hostname(), "rank": rank, "at": unix_ns() as f64 / 1e9});
    let mut marked = Marked { roots: Vec::new(), empties: Vec::new(), claims: Vec::new(), marker, began: false };
    for x in roots {
        if x.empty.is_none() && x.shared == Some(true) && rank != 0 {
            continue;
        }
        std::fs::create_dir_all(&x.dir).with_context(|| format!("creating {}", x.dir.display()))?;
        if x.empty.is_none() || rank == 0 {
            // another run's since the check, or a datagen's: refused with nothing touched, and what
            // is there still as it was checked
            let me = crate::claim::owner(&format!("{:016x}", crate::claim::random()), "aeiou run");
            let more = json!({"run": run_dir.map(|p| p.display().to_string())});
            marked.claims.push(crate::claim::take(At::Dir(x.dir.clone()), CLAIM, me, more, &|_| false).with_context(|| format!("state root {}", x.dir.display()))?);
            let same = match inspect(&x.dir)? {
                Found::Empty => x.empty.is_some(),
                Found::Manifest { m, dirty: None } => x.manifest_sha256.as_deref() == Some(&crate::canon::sha256_hex(&m)),
                _ => false,
            };
            if !same {
                bail!("state root {}: changed by another command since this run checked it: run this again, which says how it is now", x.dir.display());
            }
        }
        if let Some(m) = &x.empty {
            marked.empties.push(x);
            if put_empty(&x.dir, m, rank)? {
                continue;
            }
        }
        // (before it is written: one renamed into place may still fail to be flushed)
        marked.roots.push(x);
        write_json(&x.dir.join(DIRTY), &marked.marker)?;
    }
    Ok(marked)
}

/// An empty root's manifest `m` written, and whether it was rank 0's already: a name made only
/// where there is none (`link`), which no cached lookup answers. Where the file system has no
/// links the root is taken for this host's own.
fn put_empty(dir: &Path, m: &Value, rank: i64) -> Result<bool> {
    let path = dir.join(MANIFEST);
    if rank == 0 {
        write_json(&path, m)?;
        return Ok(false);
    }
    let tmp = dir.join(format!(".aeiou-state.tmp.{rank}"));
    let put = |m: &Value| crate::payload::replace_durably(&tmp, &path, (serde_json::to_string_pretty(m)? + "\n").as_bytes());
    std::fs::write(&tmp, b"").with_context(|| format!("writing {}", tmp.display()))?;
    let there = matches!(std::fs::hard_link(&tmp, &path), Err(e) if e.kind() == std::io::ErrorKind::AlreadyExists);
    // (a file of its own to rename: a rename between two names of one file leaves both)
    std::fs::remove_file(&tmp).with_context(|| format!("removing {}", tmp.display()))?;
    if there {
        let mut m = m.clone();
        m["shared"] = json!(true);
        m["rank"] = Value::Null;
        put(&m)?;
    } else {
        put(m)?;
    }
    Ok(there)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::Barrier;

    /// Hosts that are threads: each puts its document, waits, and takes a copy of all.
    struct Threads<'a> {
        rank: i64,
        docs: &'a Mutex<BTreeMap<i64, Value>>,
        at: &'a Barrier,
    }

    impl Talk for Threads<'_> {
        fn round(&self, mine: Value) -> Result<BTreeMap<i64, Value>> {
            self.docs.lock().unwrap().insert(self.rank, mine);
            self.at.wait();
            let all = self.docs.lock().unwrap().clone();
            self.at.wait();
            Ok(all)
        }
    }

    /// What three hosts of a shared root agree goes and is dirty, the names told all at once or
    /// two at a time: a path goes only when no host's table holds it, and one another host's run
    /// named is dirty for the host whose it is; a private root's paths stay out of it.
    #[test]
    fn hosts_unlink_only_what_none_of_them_wants() {
        let paths = |v: &[&str]| v.iter().map(|p| p.to_string()).collect::<Vec<_>>();
        let table = |v: &[&str]| Table { files: v.iter().map(|p| (p.to_string(), Ent { size: 1, mtime: -1, atime: -1, seed: 0, at: -1 })).collect(), ..Table::default() };
        // by host: its table, what its run named, what it would unlink
        let hosts = [
            (table(&["s/a", "s/b", "p/x"]), paths(&["s/c", "s/d", "s/z", "p/y"]), paths(&["s/c", "s/d", "s/z", "s/e", "p/y"])),
            (table(&["s/c", "s/e"]), paths(&["s/z"]), paths(&["s/a", "s/z", "s/w", "p/x"])),
            (table(&["s/d", "p/y"]), paths(&[]), paths(&["s/q"])),
        ];
        for a_round in [2, 1 << 20] {
            let (docs, at) = (Mutex::new(BTreeMap::new()), Barrier::new(3));
            let got: Vec<(Vec<String>, Vec<String>)> = std::thread::scope(|s| {
                let kids: Vec<_> = (0i64..)
                    .zip(&hosts)
                    .map(|(rank, (want, named, gone))| {
                        let talk = Threads { rank, docs: &docs, at: &at };
                        s.spawn(move || {
                            let (mut named, mut gone): (HashSet<String>, _) = (named.iter().cloned().collect(), gone.clone());
                            agree(&talk, &Watch::default(), 3, rank, &|p| p.starts_with("s/"), want, &mut named, &mut gone, a_round).unwrap().unwrap();
                            let mut named: Vec<String> = named.into_iter().filter(|p| want.files.contains_key(p)).collect();
                            named.sort();
                            (gone, named)
                        })
                    })
                    .collect();
                kids.into_iter().map(|k| k.join().unwrap()).collect()
            });
            assert_eq!(got[0], (paths(&["s/z", "p/y"]), paths(&[])), "{a_round}");
            // s/c was only named by host 0's run, s/e only believed there: the one is dirty
            assert_eq!(got[1], (paths(&["s/z", "s/w", "p/x"]), paths(&["s/c"])), "{a_round}");
            assert_eq!(got[2], (paths(&["s/q"]), paths(&["s/d"])), "{a_round}");
        }
    }

    /// A write of no bytes changes nothing of a file (RC5: one past the end made it longer), and a
    /// `fallocate` leaves the size its mode does (RC5: any but mode 0 was taken to leave it).
    #[test]
    fn a_state_s_sizes_follow_its_writes_and_its_fallocates() {
        let roots = ["s".to_string()];
        let after = |kind: OpKind, offset: i64, len: i64, mode: u64| {
            let mut t = Table::default();
            t.files.insert("s/a".into(), Ent { size: 8192, mtime: -9, atime: -9, seed: 1, at: -9 });
            let mut op = crate::testing::op(kind, "s/a");
            (op.offset, op.len, op.aux) = (offset, len, mode);
            t.apply(&op, -5, &roots);
            (t.files["s/a"].size, t.files["s/a"].mtime)
        };
        assert_eq!(after(OpKind::Write, 20_000, 0, 0), (8192, -9));
        assert_eq!(after(OpKind::Write, 8192, 10, 0), (8202, -5));
        use crate::ast::FallocFlag as F;
        for (mode, size) in [(&[][..], 16384), (&[F::KEEP_SIZE], 8192), (&[F::KEEP_SIZE, F::PUNCH_HOLE], 8192), (&[F::ZERO_RANGE], 16384),
            (&[F::ZERO_RANGE, F::KEEP_SIZE], 8192), (&[F::INSERT_RANGE], 8192 + 12288)] {
            assert_eq!(after(OpKind::Fallocate, 4096, 12288, F::mode(mode)).0, size, "{mode:?}");
        }
        assert_eq!(after(OpKind::Fallocate, 0, 4096, F::mode(&[F::COLLAPSE_RANGE])), (4096, -5));
    }
}
