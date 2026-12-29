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
//! at one size and seed. No tree walk, ever (§3.94 item 2).
//!
//! **The manifest** `.aeiou-state.json` at each root records the plan's identity (the
//! abstract's hash, the resolved parameters, the seed, the replicas, the content's compression),
//! the fill (its id, start, and end), the hosts, and the files; **the dirty marker**
//! `.aeiou-state.dirty`, written by `aeiou run` before its first op, records the run's directory.

use std::collections::{BTreeMap, HashMap, HashSet};
use std::io::Write;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::Mutex;

use anyhow::{anyhow, bail, Context, Result};
use serde_json::{json, Value};

use crate::eval::{build_model, Config, Model, Params};
use crate::vm::{actor_counts, Op, OpCtx, OpKind, Sink};

pub const MANIFEST: &str = ".aeiou-state.json";
pub const DIRTY: &str = ".aeiou-state.dirty";
const FORMAT: u64 = 1;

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
fn root_of<'r>(roots: &'r [String], path: &str) -> Option<&'r str> {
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
}

/// The files and directories of the state roots alive at time zero.
#[derive(Debug, Default, Clone)]
pub struct Table {
    pub files: HashMap<String, Ent>,
    /// A directory changed in the history (a file made or removed in it, or itself made): its
    /// planned mtime.
    pub dirs: HashMap<String, i64>,
}

impl Table {
    /// Apply one op of the history, planned at `plan`, to the files of `roots`.
    pub fn apply(&mut self, op: &Op, plan: i64, roots: &[String]) {
        let inside = |p: &str| root_of(roots, p).is_some();
        let path = op.path;
        match op.kind {
            OpKind::Open if inside(path) => {
                let flags = crate::backend::open_flags(op.aux);
                if flags & libc::O_CREAT != 0 && !self.files.contains_key(path) {
                    self.files.insert(path.to_string(), Ent { size: 0, mtime: plan, atime: plan, seed: op.seed });
                    self.dir_changed(path, plan, roots);
                }
                if flags & libc::O_TRUNC != 0 {
                    if let Some(e) = self.files.get_mut(path) {
                        e.size = 0;
                        e.mtime = plan;
                    }
                }
            }
            OpKind::Write if inside(path) => {
                if let Some(e) = self.files.get_mut(path) {
                    e.size = e.size.max(op.offset.saturating_add(op.len));
                    e.mtime = plan;
                    e.seed = op.seed;
                }
            }
            OpKind::Fallocate if inside(path) => {
                // mode 0 extends the size; KEEP_SIZE and the hole punches do not
                if op.aux == 0 {
                    if let Some(e) = self.files.get_mut(path) {
                        e.size = e.size.max(op.offset.saturating_add(op.len));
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
            }
            OpKind::Rename => {
                let to = op.path2.unwrap_or_default();
                let e = if inside(path) { self.files.remove(path) } else { None };
                if inside(path) {
                    self.dir_changed(path, plan, roots);
                }
                if inside(to) {
                    if let Some(e) = e {
                        self.files.insert(to.to_string(), e);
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
            }
            _ => {}
        }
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
fn instances<'a>(model: &'a Model<'a>, ranks: i64, rank: i64, rotate: i64) -> Result<Vec<(&'a str, i64, i64)>> {
    let mut out = Vec::new();
    for (template, count) in actor_counts(model)? {
        let (lo, hi) = crate::run::gpu_range(count, ranks.max(1), rank, rotate);
        out.extend((lo..hi).map(|a| (template, a, count)));
    }
    Ok(out)
}

/// The table this host's instances leave at time zero, and, with `named`, the paths in the roots
/// their ops from zero on name in the plan (ideal storage's walk).
pub fn canonical(model: &Model<'_>, roots: &[String], ranks: i64, rank: i64, rotate: i64, mut named: Option<&mut HashSet<String>>) -> Result<Table> {
    let mut table = Table::default();
    for (template, actor, count) in instances(model, ranks, rank, rotate)? {
        let sink = Walk { table: &mut table, roots, named: named.as_deref_mut() };
        crate::vm::run_actor(model, template, actor, count, sink)?;
    }
    Ok(table)
}

/// The log of a run ended (the run stopped early): the walk stops where it does.
const LOG_ENDED: &str = "the order log ended before the walk: the run stopped there";

/// The paths in the roots that a run named, from its order log in `order` (`order.rs`): the walk
/// of that run, as `dry-run --order` makes it, for this host's instances. A log that ends early (a
/// run that stopped) ends the walk there.
pub fn named_by_run(model: &Model<'_>, roots: &[String], ranks: i64, rank: i64, rotate: i64, order: &Path) -> Result<HashSet<String>> {
    let mut named = HashSet::new();
    let mut table = Table::default();
    for (template, actor, count) in instances(model, ranks, rank, rotate)? {
        let a = &model.ast.actors[template];
        let sink = Walk { table: &mut table, roots, named: Some(&mut named) };
        if !crate::ast::body_has_run_order(&a.body) {
            crate::vm::run_actor(model, template, actor, count, sink)?;
            continue;
        }
        let log = std::sync::Arc::new(Mutex::new(crate::order::Reader::open(order, template, actor)?));
        let mut vm = crate::vm::Vm::new(model, template, actor, count);
        let next = log.clone();
        vm.order_from_log(Box::new(move || {
            let r = next.lock().unwrap().next();
            r.map_err(|e| if e.to_string().contains("the log ends after") { anyhow!(LOG_ENDED) } else { e })
        }));
        vm.start(&a.body);
        let mut sink = sink;
        match crate::vm::drive(&mut vm, &mut sink) {
            Ok(()) => {}
            Err(e) if e.chain().any(|c| c.to_string() == LOG_ENDED) => {}
            Err(e) => return Err(e.context(format!("actor `{template}` instance {actor}"))),
        }
    }
    Ok(named)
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

pub fn inspect(dir: &Path) -> Result<Found> {
    let mpath = dir.join(MANIFEST);
    let dirty = match std::fs::read_to_string(dir.join(DIRTY)) {
        Ok(t) => Some(serde_json::from_str::<Value>(&t).with_context(|| format!("{}", dir.join(DIRTY).display()))?),
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => None,
        Err(e) => return Err(e).with_context(|| format!("{}", dir.join(DIRTY).display())),
    };
    match std::fs::read_to_string(&mpath) {
        Ok(t) => Ok(Found::Manifest { m: serde_json::from_str(&t).with_context(|| format!("{}", mpath.display()))?, dirty }),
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

fn write_json(path: &Path, v: &Value) -> Result<()> {
    let tmp = path.with_extension("tmp");
    std::fs::write(&tmp, serde_json::to_string_pretty(v)? + "\n").with_context(|| format!("{}", tmp.display()))?;
    std::fs::rename(&tmp, path).with_context(|| format!("{}", path.display()))?;
    Ok(())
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

enum Act<'t> {
    Write(&'t str, &'t Ent),
    Times(&'t str, &'t Ent),
    Unlink(String),
}

/// Bring each root of `roots` to `want` from what it is believed to hold (`have`, except the
/// paths `named`): the module's rule. The writes go oldest first on `writers` threads, each
/// file's times set right after it is written.
fn converge(place: &Place<'_>, roots: &[String], want: &Table, have: &Table, named: &HashSet<String>, base: i128) -> Result<BTreeMap<String, Done>> {
    let mut acts: Vec<Act<'_>> = Vec::new();
    let mut seen: HashSet<&str> = HashSet::new();
    for (p, w) in &want.files {
        seen.insert(p);
        let same = !named.contains(p.as_str()) && have.files.get(p).is_some_and(|h| h.size == w.size && h.seed == w.seed);
        acts.push(if same { Act::Times(p, w) } else { Act::Write(p, w) });
    }
    for p in have.files.keys().chain(named.iter()) {
        if !seen.contains(p.as_str()) && !want.files.contains_key(p) {
            seen.insert(p);
            acts.push(Act::Unlink(p.clone()));
        }
    }
    // oldest first, so a system that tiers or caches by age sees the files come in that order
    acts.sort_by_key(|a| match a {
        Act::Unlink(_) => i64::MIN,
        Act::Write(_, e) | Act::Times(_, e) => e.mtime,
    });
    let done: Mutex<BTreeMap<String, Done>> = Mutex::new(roots.iter().map(|r| (r.clone(), Done::default())).collect());
    let next = AtomicUsize::new(0);
    let mode = crate::datagen::Mode::new();
    let err: Mutex<Option<anyhow::Error>> = Mutex::new(None);
    // the paths named that are directories (a run's `mkdir`): removed below, once their files are
    let made: Mutex<Vec<String>> = Mutex::new(Vec::new());
    std::thread::scope(|s| {
        for _ in 0..place.writers.max(1) {
            s.spawn(|| {
                let mut w = crate::datagen::WholeWriter::new(place.compress);
                loop {
                    if err.lock().unwrap().is_some() {
                        return;
                    }
                    let i = next.fetch_add(1, Ordering::Relaxed);
                    let Some(a) = acts.get(i) else { return };
                    let r = (|| -> Result<(String, Done)> {
                        let mut d = Done::default();
                        let p = match a {
                            Act::Write(p, e) => {
                                let full = place.endpoints.path(place.root, p);
                                let seed = crate::payload::object_seed(e.seed, p);
                                w.write(&full, &mode, e.size.max(0) as u64, &|b| crate::payload::block_seed(seed, 0, b))?;
                                set_times(&full, base, e.atime, e.mtime)?;
                                d.written = 1;
                                d.bytes = e.size.max(0) as u64;
                                *p
                            }
                            Act::Times(p, e) => {
                                let full = place.endpoints.path(place.root, p);
                                // believed there, and gone (a run whose log ended before it removed it): written
                                if full.exists() {
                                    set_times(&full, base, e.atime, e.mtime)?;
                                    d.retimed = 1;
                                } else {
                                    let seed = crate::payload::object_seed(e.seed, p);
                                    w.write(&full, &mode, e.size.max(0) as u64, &|b| crate::payload::block_seed(seed, 0, b))?;
                                    set_times(&full, base, e.atime, e.mtime)?;
                                    d.written = 1;
                                    d.bytes = e.size.max(0) as u64;
                                }
                                *p
                            }
                            Act::Unlink(p) => {
                                let full = place.endpoints.path(place.root, p);
                                match std::fs::remove_file(&full) {
                                    Ok(()) => d.unlinked = 1,
                                    Err(e) if e.kind() == std::io::ErrorKind::NotFound => {}
                                    Err(e) if e.kind() == std::io::ErrorKind::IsADirectory && !have.files.contains_key(p) => made.lock().unwrap().push(p.clone()),
                                    Err(e) => return Err(e).with_context(|| format!("unlinking {}", full.display())),
                                }
                                p.as_str()
                            }
                        };
                        Ok((root_of(roots, p).unwrap_or_default().to_string(), d))
                    })();
                    match r {
                        Ok((root, d)) => {
                            let mut g = done.lock().unwrap();
                            let t = g.entry(root).or_default();
                            t.written += d.written;
                            t.bytes += d.bytes;
                            t.unlinked += d.unlinked;
                            t.retimed += d.retimed;
                        }
                        Err(e) => {
                            err.lock().unwrap().get_or_insert(e);
                            return;
                        }
                    }
                }
            });
        }
    });
    if let Some(e) = err.into_inner().unwrap() {
        return Err(e);
    }
    // directories the history left and the run did not: the plan's ones keep their times, the
    // rest go when empty (a stray directory is read by nothing, but costs a lookup)
    let made = made.into_inner().unwrap();
    let mut stray: Vec<&String> = have.dirs.keys().chain(made.iter()).collect();
    // deepest first, so a directory is empty when its turn comes
    stray.sort_by_key(|d| std::cmp::Reverse(d.matches('/').count()));
    for d in stray {
        if !want.dirs.contains_key(d) && !want.files.keys().any(|f| f.starts_with(&format!("{d}/"))) && roots.iter().all(|r| r != d) {
            let _ = std::fs::remove_dir(place.endpoints.path(place.root, d));
        }
    }
    let mut dirs: Vec<(&String, &i64)> = want.dirs.iter().collect();
    // deepest first, so a parent's time is set after its children change it
    dirs.sort_by_key(|(d, _)| std::cmp::Reverse(d.matches('/').count()));
    for (d, t) in dirs {
        let full = place.endpoints.path(place.root, d);
        if full.is_dir() {
            set_times(&full, base, *t, *t)?;
        }
    }
    Ok(done.into_inner().unwrap())
}

/// What `aeiou datagen` did to the state roots, a line each.
pub struct Made {
    pub lines: Vec<String>,
}

/// The model of a plan a manifest names, built again from its parameters, seed, and replicas:
/// the abstract must be the one given (its hash), since only the parameters are recorded.
fn model_of_manifest<'a>(loaded: &'a crate::Loaded, m: &Value) -> Result<(&'a Config, &'a Params, &'a Model<'a>)> {
    let plan = &m["plan"];
    if plan["ast_sha256"].as_str() != Some(loaded.sha256.as_str()) {
        bail!("made for another abstract (sha256 {}); this one is {}: empty the root, or run datagen with the abstract it names", plan["ast_sha256"], loaded.sha256);
    }
    // the run's scale is the runner's own (`--replicas`), not a parameter given
    let overrides = plan["params"]
        .as_object()
        .map(|o| o.iter().filter(|(k, _)| !matches!(k.as_str(), "replicas" | "gpus")).map(|(k, v)| (k.clone(), v.to_string())).collect())
        .unwrap_or_default();
    let cfg = Box::leak(Box::new(Config {
        seed: plan["seed"].as_u64().ok_or_else(|| anyhow!("its manifest has no seed"))?,
        replicas: plan["replicas"].as_i64().ok_or_else(|| anyhow!("its manifest has no replicas"))?,
        overrides,
        sets: vec![],
        st_blksize: Default::default(),
        hosts: plan["hosts"].as_i64().unwrap_or(1),
    }));
    let params = Box::leak(Box::new(Params::new(&loaded.ast, cfg)?));
    let model = Box::leak(Box::new(build_model(&loaded.ast, cfg, params)?));
    Ok((cfg, params, model))
}

/// The run's directory a dirty marker names, and its order log.
fn marked_run(dirty: &Value) -> (Option<PathBuf>, Option<PathBuf>) {
    let run = dirty["run"].as_str().map(PathBuf::from);
    let order = run.as_ref().map(|r| r.join("order")).filter(|o| o.is_dir());
    (run, order)
}

/// A new fill: its id, its start (ns since the epoch), and, with several hosts, the name of the
/// probe rank 0 leaves at each root before the gate (`probe`), so each host learns which roots
/// it shares with rank 0.
pub fn new_fill(several: bool) -> Value {
    let id = format!("{:016x}", rand_u64());
    json!({"id": id, "start": unix_ns().to_string(), "probe": several.then(|| format!("{PROBE}{id}"))})
}

/// The probe's prefix (`.aeiou`, so no workload's name, V13).
pub const PROBE: &str = ".aeiou-state-probe-";

/// Rank 0, before the gate: the probe at each state root it sees.
pub fn place_probes(loaded: &crate::Loaded, place: &Place<'_>, fill: &Value) -> Result<()> {
    let Some(name) = fill["probe"].as_str() else { return Ok(()) };
    for r in roots(&loaded.ast)? {
        let dir = place.endpoints.path(place.root, &r);
        std::fs::create_dir_all(&dir).with_context(|| format!("creating {}", dir.display()))?;
        std::fs::write(dir.join(name), b"").with_context(|| format!("{}", dir.join(name).display()))?;
    }
    Ok(())
}

fn fill_start(fill: &Value) -> i128 {
    fill["start"].as_str().and_then(|s| s.parse().ok()).unwrap_or_else(unix_ns)
}

/// The manifest of one root.
#[allow(clippy::too_many_arguments)]
fn manifest(ident: &Value, r: &str, fill: &Value, end: i128, ranks: i64, rotate: i64, rank: Option<i64>, shared: Option<bool>, hosts: Vec<Value>, files: u64, bytes: u64, fp: u64, done: &Value) -> Value {
    json!({
        "aeiou_state": FORMAT,
        "status": "complete",
        "root": r,
        "plan": ident,
        "fill": {"id": fill["id"], "start": fill_start(fill) as f64 / 1e9, "end": end as f64 / 1e9},
        "ranks": ranks, "rank_rotate": rotate,
        // shared by every host (true), one host's own (false, `rank` names it), or made by one
        // host and not probed (null)
        "shared": shared, "rank": rank,
        "hosts": hosts,
        "files": files, "bytes": bytes,
        "fingerprint": format!("{fp:016x}"),
        "done": done,
    })
}

/// Write a root's manifest and clear its marker.
fn settle(dir: &Path, m: &Value) -> Result<()> {
    std::fs::create_dir_all(dir).with_context(|| format!("creating {}", dir.display()))?;
    write_json(&dir.join(MANIFEST), m)?;
    match std::fs::remove_file(dir.join(DIRTY)) {
        Ok(()) => Ok(()),
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => Ok(()),
        Err(e) => Err(e).with_context(|| format!("{}", dir.join(DIRTY).display())),
    }
}

/// `aeiou datagen` for one host's share of the state roots (`rank` of `ranks`, the run's split
/// rotated by `rotate`) in `fill`: fill, reset, or move each to this plan's state. A root this
/// host does not share with rank 0 (rank 0's probe is not there) is its own, and it writes that
/// root's manifest; rank 0 writes the rest (`finish`). Returns this host's part, for rank 0.
#[allow(clippy::too_many_arguments)]
pub fn host_part(loaded: &crate::Loaded, cfg: &Config, model: &Model<'_>, place: &Place<'_>, ranks: i64, rank: i64, rotate: i64, fill: &Value, seen: Option<Vec<Found>>, log: &mut impl Write) -> Result<Value> {
    let roots = roots(&loaded.ast)?;
    if roots.is_empty() {
        return Ok(json!({"host": host_record(rank), "roots": []}));
    }
    let ident = identity(loaded, cfg, place.compress)?;
    let start = fill_start(fill);
    let seen = match seen {
        Some(s) => s,
        None => inspect_roots(loaded, place)?,
    };
    let found: Vec<(&String, PathBuf, Found)> = roots.iter().zip(seen).map(|(r, f)| (r, place.endpoints.path(place.root, r), f)).collect();
    let ideal_named = loaded.ast.actors.values().all(|a| !crate::ast::body_has_run_order(&a.body));
    let mut plan_named = HashSet::new();
    let want = canonical(model, &roots, ranks, rank, rotate, Some(&mut plan_named))?;
    // each root's belief and its named paths
    let mut olds: HashMap<String, Table> = HashMap::new();
    let mut have = Table::default();
    let mut named = HashSet::new();
    for (r, dir, f) in &found {
        let Found::Manifest { m, dirty } = f else { continue };
        if m["status"] != "complete" && dirty.is_none() {
            writeln!(log, "state root {}: its last datagen did not finish ({}); every file of the plan is written again", dir.display(), m["status"])?;
        }
        let key = m["plan"].to_string();
        if !olds.contains_key(&key) {
            let t = if m["plan"] == ident {
                want.clone()
            } else {
                let (_, _, om) = model_of_manifest(loaded, m).with_context(|| format!("state root {}", dir.display()))?;
                canonical(om, &roots, ranks, rank, rotate, None)?
            };
            olds.insert(key.clone(), t);
        }
        let old = &olds[&key];
        let unfinished = m["status"] != "complete";
        for (p, e) in old.files.iter().filter(|(p, _)| root_of(&roots, p) == Some(r.as_str())) {
            if unfinished {
                named.insert(p.clone());
            }
            have.files.insert(p.clone(), e.clone());
        }
        for (d, t) in old.dirs.iter().filter(|(d, _)| root_of(&roots, d) == Some(r.as_str())) {
            have.dirs.insert(d.clone(), *t);
        }
        if let Some(dirty) = dirty {
            let (run, order) = marked_run(dirty);
            let paths = match (ideal_named, &order) {
                (true, _) => plan_named.clone(),
                (false, Some(o)) => named_by_run(model_of_manifest(loaded, m).map(|x| x.2).unwrap_or(model), &roots, ranks, rank, rotate, o)?,
                (false, None) => {
                    writeln!(
                        log,
                        "state root {}: the run that changed it left its order log in {}, which is not there: every path the plan names is checked instead, and a path only that run named stays, read by nothing, until a run's check after it finds it",
                        dir.display(),
                        run.map(|r| r.join("order").display().to_string()).unwrap_or_else(|| "a directory the marker does not name".into())
                    )?;
                    plan_named.iter().chain(old.files.keys()).cloned().collect()
                }
            };
            named.extend(paths.into_iter().filter(|p| root_of(&roots, p) == Some(r.as_str())));
        }
    }
    let done = converge(place, &roots, &want, &have, &named, start)?;
    let end = unix_ns();
    let mut parts = Vec::new();
    for (r, dir, _) in &found {
        let (files, bytes) = want.count(&roots, r);
        let fp = want.fingerprint(&roots, r);
        let d = done.get(r.as_str()).cloned().unwrap_or_default();
        let dj = json!({"written": d.written, "bytes_written": d.bytes, "unlinked": d.unlinked, "retimed": d.retimed});
        let saw = fill["probe"].as_str().is_some_and(|p| dir.join(p).exists());
        if rank != 0 && !saw {
            settle(dir, &manifest(&ident, r, fill, end, ranks, rotate, Some(rank), Some(false), vec![host_record(rank)], files, bytes, fp, &dj))?;
        }
        parts.push(json!({"root": r, "dir": dir, "saw": saw, "files": files, "bytes": bytes, "fingerprint": fp.to_string(), "done": dj, "end": end.to_string()}));
    }
    Ok(json!({"host": host_record(rank), "roots": parts}))
}

/// What each state root is, in `roots` order, and the refusal that alone decides: on several
/// hosts each looks before the start gate, while no host has written, since a root they share
/// holds another host's files without a manifest once the writes begin.
pub fn inspect_roots(loaded: &crate::Loaded, place: &Place<'_>) -> Result<Vec<Found>> {
    let mut found = Vec::new();
    for r in roots(&loaded.ast)? {
        let dir = place.endpoints.path(place.root, &r);
        let f = inspect(&dir)?;
        if let Found::Unknown(n) = f {
            bail!("state root {}: {n} entries and no {MANIFEST}: what it holds cannot be known; empty it or name another root", dir.display());
        }
        found.push(f);
    }
    Ok(found)
}

/// Rank 0, once every host's part is in (`parts`, by rank): each root every other host shares
/// gets one manifest of every host's files; a root no other host shares is rank 0's own; a root
/// some share and some do not is refused. The probes go. Returns a line a root.
pub fn finish(loaded: &crate::Loaded, cfg: &Config, place: &Place<'_>, ranks: i64, rotate: i64, fill: &Value, parts: &BTreeMap<i64, Value>) -> Result<Vec<String>> {
    let ident = identity(loaded, cfg, place.compress)?;
    let mine = parts.get(&0).ok_or_else(|| anyhow!("rank 0's own part of the state is missing"))?;
    let hosts: Vec<Value> = parts.values().map(|p| p["host"].clone()).collect();
    let mut lines = Vec::new();
    for root in mine["roots"].as_array().into_iter().flatten() {
        let r = root["root"].as_str().unwrap_or_default();
        let dir = place.endpoints.path(place.root, r);
        let of = |p: &Value| p["roots"].as_array().and_then(|v| v.iter().find(|x| x["root"] == root["root"]).cloned()).unwrap_or(Value::Null);
        let others: Vec<Value> = parts.iter().filter(|(k, _)| **k != 0).map(|(_, p)| of(p)).collect();
        let n = |v: &Value, k: &str| v[k].as_u64().unwrap_or(0);
        let shared = match (others.iter().filter(|o| o["saw"] == true).count(), others.len()) {
            (_, 0) => None,
            (s, o) if s == o => Some(true),
            (0, _) => Some(false),
            (s, o) => bail!("state root {}: {s} of the {o} other hosts see it and the rest do not: a root is shared by every host or by none", dir.display()),
        };
        let all: Vec<&Value> = std::iter::once(root).chain(others.iter()).collect();
        let (with, hosts_of) = if shared == Some(true) { (all.clone(), hosts.clone()) } else { (vec![root], vec![mine["host"].clone()]) };
        let files: u64 = with.iter().map(|v| n(v, "files")).sum();
        let bytes: u64 = with.iter().map(|v| n(v, "bytes")).sum();
        let fp = with.iter().fold(0u64, |a, v| a.wrapping_add(v["fingerprint"].as_str().and_then(|s| s.parse().ok()).unwrap_or(0)));
        let sum = |k: &str| with.iter().map(|v| n(&v["done"], k)).sum::<u64>();
        let dj = json!({"written": sum("written"), "bytes_written": sum("bytes_written"), "unlinked": sum("unlinked"), "retimed": sum("retimed")});
        let end = with.iter().filter_map(|v| v["end"].as_str().and_then(|s| s.parse::<i128>().ok())).max().unwrap_or_else(unix_ns);
        let rank = (shared == Some(false)).then_some(0);
        settle(&dir, &manifest(&ident, r, fill, end, ranks, rotate, rank, shared, hosts_of, files, bytes, fp, &dj))?;
        if let Some(p) = fill["probe"].as_str() {
            let _ = std::fs::remove_file(dir.join(p));
        }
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

/// `aeiou datagen` of the state on one host: `host_part` and `finish`.
pub fn make(loaded: &crate::Loaded, cfg: &Config, model: &Model<'_>, place: &Place<'_>, ranks: i64, rank: i64, rotate: i64, log: &mut impl Write) -> Result<Made> {
    let fill = new_fill(false);
    let part = host_part(loaded, cfg, model, place, ranks, rank, rotate, &fill, None, log)?;
    let lines = finish(loaded, cfg, place, ranks, rotate, &fill, &BTreeMap::from([(0, part)]))?;
    Ok(Made { lines })
}

/// A fill's id: 64 bits of the system's randomness, else the clock's.
fn rand_u64() -> u64 {
    let mut b = [0u8; 8];
    std::fs::File::open("/dev/urandom").and_then(|mut f| std::io::Read::read_exact(&mut f, &mut b)).map_or(unix_ns() as u64, |_| u64::from_le_bytes(b))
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
            Found::Empty if !history => out.push(Root { dir, fill: None, shared: Some(true), manifest_sha256: None }),
            Found::Empty => bail!("state root {}: empty, and this plan's state at time zero is not: run `aeiou datagen` with this abstract and these options first", dir.display()),
            Found::Unknown(n) => bail!("state root {}: {n} entries and no {MANIFEST}: what it holds cannot be known; empty it or name another root", dir.display()),
            // a shared root's marker is rank 0's to judge, as rank 0 alone writes it: another
            // host may come to its check after rank 0 has marked it for this very run
            Found::Manifest { dirty: Some(d), m } if !(rank != 0 && m["shared"] == true) => bail!(
                "state root {}: changed by the run in {}, and not reset since: run `aeiou datagen` with this abstract and these options to reset it",
                dir.display(),
                d["run"].as_str().unwrap_or("an unnamed directory")
            ),
            Found::Manifest { m, .. } => {
                if m["status"] != "complete" {
                    bail!("state root {}: its datagen did not finish ({}): run `aeiou datagen` again", dir.display(), m["status"]);
                }
                if m["plan"] != ident {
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
                out.push(Root { dir, fill: Some(m["fill"].clone()), shared, manifest_sha256: Some(crate::canon::sha256_hex(&m)) });
            }
        }
    }
    let ids: HashSet<&str> = out.iter().filter_map(|x| x.fill.as_ref().and_then(|f| f["id"].as_str())).collect();
    if ids.len() > 1 {
        bail!("the state roots were made by {} datagens, not one (fill ids {}): run `aeiou datagen` over all of them", ids.len(), ids.into_iter().collect::<Vec<_>>().join(", "));
    }
    Ok(out)
}

/// The fill ids a host's check found, for the run's identity: equal on every host.
pub fn fills(roots: &[Root]) -> Vec<String> {
    let mut v: Vec<String> = roots.iter().filter_map(|x| x.fill.as_ref().and_then(|f| f["id"].as_str()).map(String::from)).collect();
    v.sort();
    v.dedup();
    v
}

/// Mark each state root this host is to mark dirty before the run's first op (rank 0 the shared
/// ones, every host its own): the run's directory, which holds its order log, so a reset finds
/// it unasked.
pub fn mark<'r>(roots: &'r [Root], rank: i64, run_dir: Option<&Path>) -> Result<Vec<&'r Root>> {
    let mut marked = Vec::new();
    for x in roots {
        if x.shared == Some(true) && rank != 0 {
            continue;
        }
        std::fs::create_dir_all(&x.dir).with_context(|| format!("creating {}", x.dir.display()))?;
        write_json(&x.dir.join(DIRTY), &json!({"aeiou_state_dirty": FORMAT, "run": run_dir.map(|p| p.display().to_string()), "host": crate::run::hostname(), "rank": rank, "at": unix_ns() as f64 / 1e9}))?;
        marked.push(x);
    }
    Ok(marked)
}
